"""acceptance #2b memory half, #3 doc-first order, #6 repo-side keys."""

import hashlib
import os
import unittest
from datetime import datetime, timezone
from unittest.mock import patch
from urllib.parse import urlparse

from elastic_transport import ApiResponseMeta, HttpHeaders
from elasticsearch import NotFoundError

EPOCH = 1793332023.415856
USER = "chief-of-staff"
URI_A = "viking://resources/specs/a.md"
URI_B = "viking://resources/specs/b.md"


def _meta(status):
    return ApiResponseMeta(status, "1.1", HttpHeaders(), 0.0, None)


def _has_confidence(value):
    if isinstance(value, dict):
        if "confidence" in value:
            return True
        return any(_has_confidence(item) for item in value.values())
    if isinstance(value, list):
        return any(_has_confidence(item) for item in value)
    return False


def _doc_id(user_id, uri):
    return user_id + "-" + hashlib.sha256(uri.encode()).hexdigest()[:32]


class ES:
    def __init__(self, fail_docs=False):
        self.calls = []
        self.fail_docs = fail_docs

    def get(self, index, id):
        raise NotFoundError("missing", _meta(404), None)

    def index(self, index, id, document):
        if self.fail_docs and index == "atlas_docs":
            raise RuntimeError("docs down")
        self.calls.append((index, id, document))
        return {"result": "created"}


def _ov(method, url, headers, body):
    return 200, {"status": "ok", "result": "doc-body"}


class YD:
    def __init__(self, conflicts):
        self.calls = []
        self.conflicts = conflicts

    def __call__(self, method, url, headers, body):
        self.calls.append(
            {"method": method, "url": url, "headers": dict(headers), "body": body}
        )
        return 200, {"conflicts": self.conflicts}


def _record(rid, text, certainty=0.8, metadata=None):
    return {
        "rid": rid,
        "text": text,
        "certainty": certainty,
        "created_at": EPOCH,
        "confidence": 1.0,
        "metadata": metadata or {},
    }


class MemoryTests(unittest.TestCase):
    def setUp(self):
        keys = (
            "YANTRIKDB_URL",
            "YANTRIKDB_TOKEN",
            "OPENVIKING_ENDPOINT",
            "OPENVIKING_API_KEY",
        )
        self._saved = {key: os.environ.get(key) for key in keys}
        os.environ["YANTRIKDB_URL"] = "http://ydb.test"
        os.environ["YANTRIKDB_TOKEN"] = "test-token"
        os.environ["OPENVIKING_ENDPOINT"] = "http://ov.test"
        os.environ["OPENVIKING_API_KEY"] = "ov-token"

    def tearDown(self):
        for key, value in self._saved.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value

    def _mem(self, es, rid):
        docs = {
            doc_id: document
            for index, doc_id, document in es.calls
            if index == "atlas_memory_semantic"
        }
        return docs[rid]

    def test_id_user_created_at_and_no_confidence(self):
        # acceptance #2b
        from migrate import run_writes

        text = "see " + URI_A
        es = ES()
        with patch(
            "atlas.memory.operations.write_memory",
            side_effect=AssertionError("write_memory"),
        ):
            run_writes(es, [_record("r1", text)], USER, _ov, YD([]))
        index, doc_id, document = [
            call for call in es.calls if call[0] == "atlas_memory_semantic"
        ][0]
        self.assertEqual(index, "atlas_memory_semantic")
        self.assertEqual(doc_id, "r1")
        self.assertEqual(document["user_id"], USER)
        self.assertEqual(document["text"], text)
        self.assertIsInstance(document["created_at"], str)
        self.assertIn("T", document["created_at"])
        parsed = datetime.fromisoformat(document["created_at"].replace("Z", "+00:00"))
        self.assertAlmostEqual(parsed.timestamp(), EPOCH, delta=1e-3)
        self.assertFalse(_has_confidence(document))

    def test_metadata_keys(self):
        # acceptance #6
        from migrate import run_writes

        one = _record(
            "r1",
            "see " + URI_A + " viking://resources/output/",
            metadata={"session_id": "sess-1"},
        )
        many = _record(
            "r2",
            URI_A + " " + URI_B,
            metadata={"consolidated_from": ["pred-1"]},
        )
        bare = _record("r3", "no uri here")
        es = ES()
        run_writes(es, [one, many, bare], USER, _ov, YD([]))
        first = self._mem(es, "r1")
        second = self._mem(es, "r2")
        third = self._mem(es, "r3")
        self.assertEqual(first["metadata"]["certainty"], 0.8)
        self.assertEqual(first["metadata"]["migrated_from"], "yantrikdb")
        self.assertEqual(first["metadata"]["source_rid"], "r1")
        self.assertEqual(first["metadata"]["session_id"], "sess-1")
        self.assertNotIn("consolidated_from", first["metadata"])
        self.assertEqual(first["metadata"]["viking_uri"], URI_A)
        self.assertNotIn("viking_uris", first["metadata"])
        self.assertEqual(first["metadata"]["document_id"], _doc_id(USER, URI_A))
        self.assertNotIn("document_ids", first["metadata"])
        self.assertEqual(second["metadata"]["viking_uris"], [URI_A, URI_B])
        self.assertNotIn("viking_uri", second["metadata"])
        self.assertEqual(
            second["metadata"]["document_ids"],
            [_doc_id(USER, URI_A), _doc_id(USER, URI_B)],
        )
        self.assertNotIn("document_id", second["metadata"])
        self.assertEqual(second["metadata"]["consolidated_from"], ["pred-1"])
        self.assertNotIn("session_id", second["metadata"])
        self.assertNotIn("session_id", third["metadata"])
        self.assertNotIn("consolidated_from", third["metadata"])
        self.assertNotIn("viking_uri", third["metadata"])
        self.assertNotIn("document_id", third["metadata"])
        self.assertIn(URI_A, first["text"])

    def test_conflicts_both_sides_only(self):
        # acceptance #2b
        from migrate import run_writes

        pairs = [
            {
                "conflict_id": "c-both",
                "memory_a": "r1",
                "memory_b": "r2",
                "priority": "high",
            },
            {"conflict_id": "c-one", "memory_a": "r1", "memory_b": "r9"},
            {"conflict_id": "c-none", "memory_a": "r8", "memory_b": "r9"},
        ]
        yd = YD(pairs)
        es = ES()
        summary = run_writes(
            es,
            [_record("r1", "a"), _record("r2", "b"), _record("r3", "c")],
            USER,
            _ov,
            yd,
        )
        kept = {
            "conflict_id": "c-both",
            "memory_a": "r1",
            "memory_b": "r2",
        }
        self.assertEqual(summary["conflict_pairs"], 1)
        self.assertEqual(self._mem(es, "r1")["metadata"]["conflicts"], [kept])
        self.assertEqual(self._mem(es, "r2")["metadata"]["conflicts"], [kept])
        self.assertEqual(
            self._mem(es, "r1")["metadata"]["conflicts"],
            self._mem(es, "r2")["metadata"]["conflicts"],
        )
        self.assertNotIn("conflicts", self._mem(es, "r3")["metadata"])
        self.assertEqual(set(kept), {"conflict_id", "memory_a", "memory_b"})
        self.assertTrue(yd.calls)
        self.assertTrue(all(call["method"] == "GET" for call in yd.calls))
        self.assertTrue(
            all(urlparse(call["url"]).path == "/v1/conflicts" for call in yd.calls)
        )
        self.assertTrue(
            all(call["headers"]["Authorization"] == "Bearer test-token" for call in yd.calls)
        )
        self.assertFalse(any("resolve" in call["url"] for call in yd.calls))

    def test_docs_before_memories(self):
        # acceptance #3
        from migrate import run_writes

        es = ES()
        run_writes(es, [_record("r1", "see " + URI_A)], USER, _ov, YD([]))
        names = [index for index, _doc_id, _document in es.calls]
        doc_at = [i for i, name in enumerate(names) if name == "atlas_docs"]
        mem_at = [i for i, name in enumerate(names) if name == "atlas_memory_semantic"]
        self.assertTrue(doc_at)
        self.assertTrue(mem_at)
        self.assertLess(max(doc_at), min(mem_at))
        failing = ES(fail_docs=True)
        with self.assertRaises(RuntimeError):
            run_writes(failing, [_record("r1", "see " + URI_A)], USER, _ov, YD([]))
        self.assertFalse(
            any(index == "atlas_memory_semantic" for index, _doc_id, _document in failing.calls)
        )
