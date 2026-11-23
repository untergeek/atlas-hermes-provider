"""acceptance #5: consolidate/dedup strict JSON, one retry, response_format fallback."""

import unittest
from unittest.mock import patch

from elastic_transport import ApiResponseMeta, HttpHeaders
from elasticsearch import ApiError

from atlas.memory.state import episodes_since


def _api_error(status, retry_after=None):
    headers = {}
    if retry_after is not None:
        headers["Retry-After"] = str(retry_after)
    meta = ApiResponseMeta(status, "1.1", HttpHeaders(headers), 0.0, None)
    return ApiError(str(status), meta, {"error": status})


def _http_400():
    import requests
    response = requests.Response()
    response.status_code = 400
    err = requests.HTTPError("400")
    err.response = response
    return err


class _Ctx:
    def __init__(self, chat, existing=None):
        self.chat = chat
        self.existing = existing or []
        self.watermark = []

    def __enter__(self):
        self.stack = [
            patch("atlas.consolidate.ensure_watermark", return_value="2020-01-01T00:00:00Z"),
            patch("atlas.consolidate.episodes_since", return_value=[
                {"id": "e1", "source": {"text": "hello there", "timestamp": "2020-01-02T00:00:00Z"}},
            ]),
            patch("atlas.consolidate.episodes_before", return_value=[]),
            patch("atlas.consolidate.list_memories", side_effect=self._list),
            patch("atlas.consolidate.complete_chat", side_effect=self.chat),
            patch("atlas.consolidate.deduplicate", side_effect=self._dedup),
            patch("atlas.consolidate.set_watermark", side_effect=self._stamp),
        ]
        for item in self.stack:
            item.start()
        return self

    def __exit__(self, *exc):
        for item in reversed(self.stack):
            item.stop()
        return False

    def _list(self, es, user_id, memory_type, **kwargs):
        if memory_type == "semantic":
            return self.existing
        return []

    def _dedup(self, es, *, user_id, candidates, **kwargs):
        return candidates, [], []

    def _stamp(self, *args, **kwargs):
        self.watermark.append((args, kwargs))


def _fact(text, **extra):
    body = {"text": text, "supporting_episode_ids": ["e1"]}
    body.update(extra)
    return body


class ConsolidateDedupTests(unittest.TestCase):
    def test_malformed_json_retries_once(self):
        # acceptance #5
        calls = []

        def chat(**kwargs):
            calls.append(kwargs)
            if len(calls) == 1:
                return "not json"
            return '{"new_facts": [{"text": "A kept fact", "supporting_episode_ids": ["e1"]}]}'

        with _Ctx(chat):
            from atlas.consolidate import consolidate
            result = consolidate(object(), user_id="u", dry_run=True, elasticsearch_url="http://es", api_key="k")
        self.assertEqual(len(calls), 2)
        self.assertEqual([fact["text"] for fact in result["candidates"]], ["A kept fact"])

    def test_second_failure_does_not_advance_watermark(self):
        # acceptance #5
        calls = []

        def chat(**kwargs):
            calls.append(kwargs)
            return "still not json"

        with _Ctx(chat) as ctx:
            with self.assertLogs("atlas.consolidate", level="ERROR") as logs:
                from atlas.consolidate import consolidate
                result = consolidate(object(), user_id="u", dry_run=True, elasticsearch_url="http://es", api_key="k")
        self.assertEqual(len(calls), 2)
        self.assertEqual(len(logs.output), 1)
        self.assertIn("malformed JSON", logs.output[0])
        self.assertEqual(ctx.watermark, [])
        self.assertEqual(result.get("error"), "bad_json")

    def test_hallucinated_id_rejected_valid_fact_lands(self):
        # acceptance #5
        calls = []

        def chat(**kwargs):
            calls.append(kwargs)
            return (
                '{"new_facts": ['
                '{"text": "A kept fact", "supporting_episode_ids": ["e1"], "supersedes_id": "fact-1"},'
                '{"text": "A dropped fact", "supporting_episode_ids": ["nope"]},'
                '{"text": "Also dropped", "supporting_episode_ids": ["e1"], "supersedes_id": "missing"}'
                ']}'
            )

        with _Ctx(chat, existing=[{"id": "fact-1", "source": {"text": "old"}}]):
            from atlas.consolidate import consolidate
            result = consolidate(object(), user_id="u", dry_run=True, elasticsearch_url="http://es", api_key="k")
        self.assertEqual(len(calls), 1)
        self.assertEqual([fact["text"] for fact in result["candidates"]], ["A kept fact"])
        self.assertEqual(result["candidates"][0]["supersedes_id"], "fact-1")

    def test_optional_procedure_fields_do_not_retry(self):
        # acceptance #5
        calls = []

        def chat(**kwargs):
            calls.append(kwargs)
            return '{"new_facts": [{"text": "A kept fact", "supporting_episode_ids": ["e1"]}]}'

        with _Ctx(chat):
            from atlas.consolidate import consolidate
            result = consolidate(object(), user_id="u", dry_run=True, elasticsearch_url="http://es", api_key="k")
        self.assertEqual(len(calls), 1)
        self.assertEqual(result["new_procedures"], [])
        self.assertEqual(result["procedural_updates"], [])
        self.assertEqual([fact["text"] for fact in result["candidates"]], ["A kept fact"])

    def test_response_format_400_falls_back_to_prompt_only(self):
        # acceptance #5
        calls = []

        def chat(**kwargs):
            calls.append(dict(kwargs))
            if "response_format" in kwargs:
                raise _http_400()
            return '{"new_facts": [{"text": "A kept fact", "supporting_episode_ids": ["e1"]}]}'

        with _Ctx(chat):
            with self.assertLogs("atlas.consolidate", level="WARNING") as logs:
                from atlas.consolidate import consolidate
                result = consolidate(object(), user_id="u", dry_run=True, elasticsearch_url="http://es", api_key="k")
        self.assertEqual(len(calls), 2)
        self.assertIn("response_format", calls[0])
        self.assertEqual(calls[0]["response_format"]["type"], "json_schema")
        self.assertNotIn("response_format", calls[1])
        self.assertIn(
            "consolidate: response_format rejected (HTTP 400); retrying prompt-only",
            "\n".join(logs.output),
        )
        self.assertEqual([fact["text"] for fact in result["candidates"]], ["A kept fact"])

    def test_dedup_rejects_hallucinated_id_and_keeps_on_second_failure(self):
        # acceptance #5
        calls = []

        def chat(**kwargs):
            calls.append(kwargs)
            return '{"verdicts": [{"n": 1, "decision": "duplicate", "existing_id": "hallucinated"}]}'

        def neighbours(es, user_id, text, k=8):
            return [{"id": "real", "source": {"text": "zzzz qqqq unrelated"}}]

        with patch("atlas.dedup._neighbours", neighbours):
            with patch("atlas.dedup.complete_chat", chat):
                from atlas.dedup import deduplicate
                kept, dropped, linked = deduplicate(
                    object(),
                    user_id="u",
                    candidates=[{"text": "alpha fact about widgets"}],
                    elasticsearch_url="http://es",
                    api_key="k",
                )
        self.assertEqual(len(calls), 1)
        self.assertEqual([fact["text"] for fact in kept], ["alpha fact about widgets"])
        self.assertEqual(dropped, [])
        self.assertEqual(linked, [])

        calls.clear()

        def bad(**kwargs):
            calls.append(kwargs)
            return "not json"

        with patch("atlas.dedup._neighbours", neighbours):
            with patch("atlas.dedup.complete_chat", bad):
                kept, dropped, linked = deduplicate(
                    object(),
                    user_id="u",
                    candidates=[{"text": "alpha fact about widgets"}, {"text": "beta fact about gadgets"}],
                    elasticsearch_url="http://es",
                    api_key="k",
                )
        self.assertEqual(len(calls), 2)
        self.assertEqual(
            [fact["text"] for fact in kept],
            ["alpha fact about widgets", "beta fact about gadgets"],
        )
        self.assertEqual(dropped, [])

    def test_episodes_since_retries_429(self):
        # acceptance #5
        calls = []

        def search(**kwargs):
            calls.append(kwargs)
            if len(calls) == 1:
                raise _api_error(429, 0)
            return {"hits": {"hits": [{"_id": "e1", "_source": {"text": "hi"}}]}}

        class ES:
            pass

        ES.search = staticmethod(search)
        with patch("atlas.memory.operations.time.sleep"):
            rows = episodes_since(ES(), user_id="u", since="2020-01-01T00:00:00Z", limit=5)
        self.assertEqual(len(calls), 2)
        self.assertEqual(rows, [{"id": "e1", "source": {"text": "hi"}}])
