"""acceptance #6: 429/503 retry contract, keyed writes, rerank fallback."""

import unittest
from unittest.mock import patch

from elastic_transport import ApiResponseMeta, HttpHeaders
from elasticsearch import ApiError

from atlas.memory.operations import (
    TransientError,
    list_memories,
    recall_memory,
    write_memory,
)


def _api_error(status, retry_after=None):
    headers = {}
    if retry_after is not None:
        headers["Retry-After"] = str(retry_after)
    meta = ApiResponseMeta(status, "1.1", HttpHeaders(headers), 0.0, None)
    return ApiError(str(status), meta, {"error": status})


def _hit(doc_id, text="kept"):
    return {"_id": doc_id, "_index": "atlas_memory_semantic", "_score": 1.0, "_source": {"text": text, "user_id": "u"}}


class _SearchES:
    def __init__(self, search):
        self.search = search

    def inference(self):
        raise AssertionError("inference was not expected")


class RetryContractTests(unittest.TestCase):
    def test_read_429_then_success(self):
        # acceptance #6
        calls = []

        def search(**kwargs):
            calls.append(kwargs)
            if len(calls) == 1:
                raise _api_error(429, 0)
            return {"hits": {"hits": [_hit("doc1")]}}

        with patch("atlas.memory.operations.time.sleep"):
            rows = list_memories(_SearchES(search), user_id="u", memory_type="semantic")
        self.assertEqual(len(calls), 2)
        self.assertEqual(rows, [{"id": "doc1", "source": {"text": "kept", "user_id": "u"}}])

    def test_retry_after_honoured(self):
        # acceptance #6
        calls = []
        sleeps = []

        def search(**kwargs):
            calls.append(kwargs)
            if len(calls) == 1:
                raise _api_error(429, 7)
            return {"hits": {"hits": [_hit("doc1")]}}

        def fake_sleep(seconds):
            sleeps.append(seconds)

        with patch("atlas.memory.operations.time.sleep", fake_sleep):
            list_memories(_SearchES(search), user_id="u", memory_type="semantic")
        self.assertEqual(sleeps, [7.0])

    def test_exhausted_retries_raise_transient(self):
        # acceptance #6
        calls = []

        def search(**kwargs):
            calls.append(kwargs)
            raise _api_error(429, 0)

        with patch("atlas.memory.operations.time.sleep"):
            with self.assertRaises(TransientError):
                list_memories(_SearchES(search), user_id="u", memory_type="semantic")
        self.assertEqual(len(calls), 3 + 1)

    def test_unkeyed_write_does_not_retry(self):
        # acceptance #6
        calls = []

        class ES:
            def index(self, **kwargs):
                calls.append(kwargs)
                raise _api_error(429)

        with self.assertRaises(ApiError):
            write_memory(ES(), user_id="u", memory_type="episodic", text="note")
        self.assertEqual(len(calls), 1)

    def test_keyed_write_deterministic_and_retries(self):
        # acceptance #6
        class OK:
            def index(self, **kwargs):
                return {}

        first = write_memory(OK(), user_id="u", memory_type="episodic", text="note", idempotency_key="k")
        second = write_memory(OK(), user_id="u", memory_type="episodic", text="note", idempotency_key="k")
        other = write_memory(OK(), user_id="u", memory_type="episodic", text="note", idempotency_key="other")
        self.assertEqual(first["id"], second["id"])
        self.assertNotEqual(first["id"], other["id"])

        calls = []

        class Flaky:
            def index(self, **kwargs):
                calls.append(kwargs["id"])
                if len(calls) == 1:
                    raise _api_error(429, 1)
                return {}

        with patch("atlas.memory.operations.time.sleep"):
            landed = write_memory(
                Flaky(), user_id="u", memory_type="episodic", text="note", idempotency_key="k",
            )
        self.assertEqual(len(calls), 2)
        self.assertEqual(calls[0], calls[1])
        self.assertEqual(landed["id"], first["id"])

    def test_rerank_exhaustion_falls_back_and_logs_endpoint(self):
        # acceptance #6
        class Inference:
            def inference(self, **kwargs):
                raise _api_error(429)

        class ES:
            def search(self, **kwargs):
                return {"hits": {"hits": [_hit("a", "alpha"), _hit("b", "beta")]}}

            inference = Inference()

        with patch("atlas.memory.operations.time.sleep"):
            with self.assertLogs("atlas.memory.operations", level="WARNING") as logs:
                hits = recall_memory(ES(), query="alpha", user_id="u", k=2)
        self.assertEqual([hit["id"] for hit in hits], ["a", "b"])
        self.assertTrue(any(".jina-reranker-v3.5" in line for line in logs.output))
        self.assertTrue(any("rerank call failed; falling back to RRF order" in line for line in logs.output))

    def test_bulk_stats_failure_does_not_fail_recall(self):
        # acceptance #6
        class ES:
            def search(self, **kwargs):
                return {"hits": {"hits": [_hit("a", "alpha")]}}

        with patch("atlas.memory.operations.es_helpers.bulk", side_effect=RuntimeError("bulk down")):
            hits = recall_memory(ES(), query="alpha", user_id="u", rerank=False, update_stats=True)
        self.assertEqual([hit["id"] for hit in hits], ["a"])

    def test_consolidate_and_dedup_pass_chat_credentials(self):
        # acceptance #6
        recorded = []

        def fake_chat(**kwargs):
            recorded.append(kwargs)
            return "{}"

        episode = {"id": "e1", "source": {"text": "hello there", "timestamp": "2020-01-02T00:00:00Z"}}
        with patch("atlas.consolidate.ensure_watermark", return_value="2020-01-01T00:00:00Z"):
            with patch("atlas.consolidate.episodes_since", return_value=[episode]):
                with patch("atlas.consolidate.episodes_before", return_value=[]):
                    with patch("atlas.consolidate.list_memories", return_value=[]):
                        with patch("atlas.consolidate.complete_chat", fake_chat):
                            from atlas.consolidate import consolidate
                            consolidate(
                                object(),
                                user_id="u",
                                dry_run=True,
                                elasticsearch_url="http://es.example",
                                api_key="key-1",
                            )
        self.assertEqual(recorded[-1]["elasticsearch_url"], "http://es.example")
        self.assertEqual(recorded[-1]["api_key"], "key-1")

        recorded.clear()

        def fake_neighbours(es, user_id, text, k=8):
            return [{"id": "n1", "source": {"text": "zzzz qqqq unrelated"}}]

        with patch("atlas.dedup._neighbours", fake_neighbours):
            with patch("atlas.dedup.complete_chat", fake_chat):
                from atlas.dedup import deduplicate
                deduplicate(
                    object(),
                    user_id="u",
                    candidates=[{"text": "alpha fact about widgets"}],
                    elasticsearch_url="http://es.example",
                    api_key="key-1",
                )
        self.assertEqual(len(recorded), 1)
        self.assertEqual(recorded[0]["elasticsearch_url"], "http://es.example")
        self.assertEqual(recorded[0]["api_key"], "key-1")
