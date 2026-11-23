"""acceptance #2b: atlas_docs init, doc writes, idempotency, oversize, read-error, retry."""

import hashlib
import json
import os
import unittest
from pathlib import Path
from unittest.mock import patch
from urllib.parse import parse_qs, urlparse

from elastic_transport import ApiResponseMeta, HttpHeaders
from elasticsearch import BadRequestError, NotFoundError

ROOT = Path(__file__).resolve().parents[1]
MAPPING = ROOT / "atlas" / "memory" / "mappings" / "atlas_docs.json"
OVERSIZE = 8 * 1024 * 1024


def _meta(status):
    return ApiResponseMeta(status, "1.1", HttpHeaders(), 0.0, None)


class StatusError(Exception):
    def __init__(self, status):
        super().__init__(str(status))
        self.status_code = status


class FakeES:
    def __init__(self, exists=False):
        self._exists = exists
        self.create_calls = []
        self.put_calls = []
        self.index_calls = []
        self.get_calls = []
        self.get_impl = None
        self.index_impl = None
        self.indices = self

    def exists(self, index):
        return self._exists

    def create(self, index, body):
        self.create_calls.append((index, body))

    def put_mapping(self, index, body):
        self.put_calls.append((index, body))

    def get(self, index, id):
        self.get_calls.append((index, id))
        if self.get_impl is not None:
            return self.get_impl(index, id)
        raise NotFoundError("missing", _meta(404), None)

    def index(self, index, id, document):
        self.index_calls.append({"index": index, "id": id, "document": document})
        if self.index_impl is not None:
            return self.index_impl(index, id, document)
        return {"result": "created"}


def _ok_transport(text):
    def transport(method, url, headers, body):
        transport.calls.append((method, url, headers, body))
        return 200, {"status": "ok", "result": text}

    transport.calls = []
    return transport


class WriteTests(unittest.TestCase):
    def setUp(self):
        self._saved = {
            key: os.environ.get(key)
            for key in ("OPENVIKING_ENDPOINT", "OPENVIKING_API_KEY")
        }
        os.environ["OPENVIKING_ENDPOINT"] = "http://ov.test"
        os.environ["OPENVIKING_API_KEY"] = "ov-token"

    def tearDown(self):
        for key, value in self._saved.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value

    def test_init_create_and_put_mapping(self):
        # acceptance #2b
        from migrate import init_atlas_docs

        body = json.loads(MAPPING.read_text(encoding="utf-8"))
        props = body["mappings"]["properties"]
        self.assertEqual(props["document_id"], {"type": "keyword"})
        self.assertEqual(props["user_id"], {"type": "keyword"})
        self.assertEqual(props["text"]["type"], "text")
        self.assertEqual(props["text"]["copy_to"], "semantic_content")
        self.assertEqual(
            props["semantic_content"]["inference_id"],
            ".jina-embeddings-v5-text-small",
        )
        self.assertEqual(props["metadata"], {"type": "flattened"})
        absent = FakeES(exists=False)
        init_atlas_docs(absent)
        init_atlas_docs(absent)
        self.assertEqual(absent.create_calls[0][0], "atlas_docs")
        self.assertEqual(absent.create_calls[0][1], body)
        self.assertFalse(absent.put_calls)
        present = FakeES(exists=True)
        init_atlas_docs(present)
        init_atlas_docs(present)
        self.assertEqual(present.put_calls[0], ("atlas_docs", body["mappings"]))
        self.assertFalse(present.create_calls)

        def raise_bad(index, body):
            raise BadRequestError("bad mapping", _meta(400), {"error": "bad"})

        present.put_mapping = raise_bad
        init_atlas_docs(present)

    def test_identical_sha_skips_and_changed_updates(self):
        # acceptance #2b
        from migrate import write_docs

        uri = "viking://resources/specs/a.md"
        text = "same-body"
        digest = hashlib.sha256(text.encode()).hexdigest()
        es = FakeES()
        es.get_impl = lambda index, id: {
            "_source": {"metadata": {"content_sha256": digest}}
        }
        with patch("atlas.memory.operations.write_memory") as write_memory:
            summary = write_docs(es, [uri], "chief-of-staff", _ok_transport(text))
            write_memory.assert_not_called()
        self.assertEqual(es.index_calls, [])
        self.assertEqual(summary["skipped"], [])
        es.index_calls.clear()
        es.get_impl = lambda index, id: {
            "_source": {"metadata": {"content_sha256": "0" * 64}}
        }
        write_docs(es, [uri], "chief-of-staff", _ok_transport("changed-body"))
        self.assertEqual(len(es.index_calls), 1)
        self.assertEqual(es.index_calls[0]["id"], es.index_calls[0]["document"]["document_id"])

    def test_document_id_formula(self):
        # acceptance #2b
        uris = (
            "viking://resources/specs/a.md",
            "viking://resources/specs/b.md",
        )
        ids = {}
        for user_id in ("chief-of-staff", "agent-two"):
            for uri in uris:
                from migrate import write_docs

                es = FakeES()
                write_docs(es, [uri], user_id, _ok_transport("body"))
                self.assertEqual(len(es.index_calls), 1)
                call = es.index_calls[0]
                digest = hashlib.sha256(uri.encode()).hexdigest()[:32]
                expected = user_id + "-" + digest
                self.assertEqual(call["id"], expected)
                self.assertEqual(call["document"]["document_id"], expected)
                self.assertEqual(call["index"], "atlas_docs")
                self.assertEqual(len(digest), 32)
                self.assertNotIn(":", expected)
                self.assertEqual(call["document"]["user_id"], user_id)
                self.assertEqual(call["document"]["metadata"]["viking_uri"], uri)
                self.assertEqual(call["document"]["metadata"]["migrated_from"], "yantrikdb")
                self.assertEqual(
                    call["document"]["metadata"]["content_sha256"],
                    hashlib.sha256(b"body").hexdigest(),
                )
                self.assertEqual(call["document"]["metadata"]["size"], 4)
                ids[(user_id, uri)] = expected
        self.assertNotEqual(ids[("chief-of-staff", uris[0])], ids[("chief-of-staff", uris[1])])
        self.assertNotEqual(ids[("chief-of-staff", uris[0])], ids[("agent-two", uris[0])])

    def test_oversize_and_read_errors(self):
        # acceptance #2b
        from migrate import write_docs

        uri = "viking://resources/specs/big.md"
        text = "x" * (OVERSIZE + 1)
        es = FakeES()
        write_docs(es, [uri], "chief-of-staff", _ok_transport(text))
        document = es.index_calls[0]["document"]
        self.assertNotIn("text", document.keys())
        self.assertEqual(document["metadata"]["viking_uri"], uri)
        self.assertEqual(document["metadata"]["size"], OVERSIZE + 1)
        bad = "viking://resources/specs/bad.md"
        good = "viking://resources/specs/good.md"

        def transport(method, url, headers, body):
            target = parse_qs(urlparse(url).query)["uri"][0]
            if target == bad:
                return 500, None
            return 200, {"status": "ok", "result": "ok-body"}

        es = FakeES()
        with self.assertLogs("migrate", level="WARNING") as logs:
            summary = write_docs(es, [bad, good], "chief-of-staff", transport)
        self.assertEqual(summary["skipped"], [bad])
        self.assertTrue(any(bad in line for line in logs.output))
        self.assertEqual(len(es.index_calls), 1)
        self.assertEqual(es.index_calls[0]["document"]["metadata"]["viking_uri"], good)
        es = FakeES()

        def get_impl(index, id):
            if id.endswith(hashlib.sha256(bad.encode()).hexdigest()[:32]):
                raise RuntimeError("es read down")
            raise NotFoundError("missing", _meta(404), None)

        es.get_impl = get_impl
        summary = write_docs(es, [bad, good], "chief-of-staff", _ok_transport("ok-body"))
        self.assertEqual(summary["skipped"], [bad])
        self.assertEqual(
            [call["document"]["metadata"]["viking_uri"] for call in es.index_calls],
            [good],
        )

    def test_retry_call_on_index(self):
        # acceptance #2b
        from migrate import write_docs

        uri = "viking://resources/specs/a.md"
        es = FakeES()
        calls = {"n": 0}

        def index_impl(index, id, document):
            calls["n"] += 1
            if calls["n"] == 1:
                raise StatusError(429)
            return {"result": "created"}

        es.index_impl = index_impl
        write_docs(es, [uri], "chief-of-staff", _ok_transport("body"))
        self.assertEqual(calls["n"], 2)
        transport = _ok_transport("body")
        write_docs(FakeES(), [uri], "chief-of-staff", transport)
        url = urlparse(transport.calls[0][1])
        self.assertEqual(url.path, "/api/v1/content/read")
        self.assertEqual(parse_qs(url.query)["uri"], [uri])
        self.assertEqual(parse_qs(url.query)["raw"], ["true"])
        self.assertEqual(transport.calls[0][2]["Authorization"], "Bearer ov-token")
