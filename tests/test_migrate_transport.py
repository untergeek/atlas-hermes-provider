"""acceptance #2b, C4, N3: init command, raising transport + retry, memory sha256, parity status."""

import hashlib
import json
import os
import unittest
from contextlib import redirect_stdout
from io import StringIO
from types import SimpleNamespace
from unittest.mock import patch

import requests
from elastic_transport import ApiResponseMeta, HttpHeaders
from elasticsearch import NotFoundError


def _meta(status):
    return ApiResponseMeta(status, "1.1", HttpHeaders(), 0.0, None)


class FakeES:
    def __init__(self, exists=False):
        self._exists = exists
        self.indices = self
        self.create_calls = []
        self.put_calls = []
        self.index_calls = []
        self.get_impl = None

    def exists(self, index):
        return self._exists

    def create(self, index, body):
        self.create_calls.append((index, body))
        self._exists = True

    def put_mapping(self, index, body):
        self.put_calls.append((index, body))

    def get(self, index, id):
        if self.get_impl is not None:
            return self.get_impl(index, id)
        raise NotFoundError("missing", _meta(404), None)

    def index(self, index, id, document):
        self.index_calls.append((index, id, document))
        return {"result": "created"}


def _resp(status, payload=None):
    content = b"" if payload is None else json.dumps(payload).encode("utf-8")
    return SimpleNamespace(
        status_code=status,
        content=content,
        headers={"Retry-After": "0"},
        json=lambda: payload,
    )


class TransportAndRepairTests(unittest.TestCase):
    def setUp(self):
        keys = (
            "YANTRIKDB_URL",
            "YANTRIKDB_TOKEN",
            "OPENVIKING_ENDPOINT",
            "OPENVIKING_API_KEY",
        )
        self._saved = {key: os.environ.get(key) for key in keys}
        os.environ["YANTRIKDB_URL"] = "http://ydb.test"
        os.environ["YANTRIKDB_TOKEN"] = "ydb-token"
        os.environ["OPENVIKING_ENDPOINT"] = "http://ov.test"
        os.environ["OPENVIKING_API_KEY"] = "ov-token"

    def tearDown(self):
        for key, value in self._saved.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value

    def test_requests_transport_raises_on_429_and_503(self):
        # acceptance #2b
        from migrate import requests_transport

        for code in (429, 503):
            with patch("requests.get", return_value=_resp(code)) as get_mock:
                with self.assertRaises(requests.HTTPError) as ctx:
                    requests_transport("GET", "http://ydb.test/v1/records", {}, None)
                self.assertEqual(ctx.exception.response.status_code, code)
                self.assertEqual(ctx.exception.status_code, code)
                self.assertEqual(get_mock.call_count, 1)
            with patch("requests.post", return_value=_resp(code)) as post_mock:
                with self.assertRaises(requests.HTTPError) as ctx:
                    requests_transport("POST", "http://ydb.test/v1/recall", {}, {})
                self.assertEqual(ctx.exception.response.status_code, code)
                self.assertEqual(post_mock.call_count, 1)

    def test_yantrikdb_recall_retries_429_via_requests_transport(self):
        # acceptance #2b
        from migrate import TERMS, enumerate_records, requests_transport

        gets = [_resp(404)]
        posts = [_resp(429)] + [
            _resp(200, {"results": [{"rid": "r1"}] if i == 0 else []})
            for i in range(len(TERMS))
        ]
        with patch("requests.get", side_effect=gets) as get_mock, patch(
            "requests.post", side_effect=posts
        ) as post_mock:
            records, _series, fallback = enumerate_records(
                "chief-of-staff:hermes:default",
                "http://ydb.test",
                "ydb-token",
                requests_transport,
                TERMS,
            )
        self.assertTrue(fallback)
        self.assertEqual([r["rid"] for r in records], ["r1"])
        self.assertEqual(get_mock.call_count, 1)
        self.assertEqual(post_mock.call_count, len(TERMS) + 1)

    def test_openviking_read_retries_429_via_requests_transport(self):
        # acceptance #2b
        from migrate import read_openviking, requests_transport

        responses = [_resp(429), _resp(200, {"status": "ok", "result": "ov-body"})]
        with patch("requests.get", side_effect=responses) as get_mock:
            body = read_openviking("viking://resources/specs/a.md", requests_transport)
        self.assertEqual(body, "ov-body")
        self.assertEqual(get_mock.call_count, 2)

    def test_404_records_not_retried_and_falls_back_to_union(self):
        # acceptance #2b
        from migrate import TERMS, enumerate_records, requests_transport

        posts = [
            _resp(200, {"results": [{"rid": "r-union"}] if i == 0 else []})
            for i in range(len(TERMS))
        ]
        with patch("requests.get", return_value=_resp(404)) as get_mock, patch(
            "requests.post", side_effect=posts
        ) as post_mock:
            records, _series, fallback = enumerate_records(
                "chief-of-staff:hermes:default",
                "http://ydb.test",
                "ydb-token",
                requests_transport,
                TERMS,
            )
        self.assertTrue(fallback)
        self.assertEqual([r["rid"] for r in records], ["r-union"])
        self.assertEqual(get_mock.call_count, 1)
        self.assertEqual(post_mock.call_count, len(TERMS))

    def test_init_command_parses_and_initializes_without_es_index(self):
        # acceptance #2b
        from migrate import build_parser, main

        self.assertEqual(build_parser().parse_args(["init"]).command, "init")
        es = FakeES(exists=False)
        buf = StringIO()
        with redirect_stdout(buf):
            rc = main(["init"], es=es)
        self.assertEqual(rc, 0)
        self.assertEqual(len(es.create_calls), 1)
        self.assertEqual(es.index_calls, [])
        buf2 = StringIO()
        with redirect_stdout(buf2):
            rc2 = main(["init"], es=es)
        self.assertEqual(rc2, 0)
        self.assertEqual(len(es.put_calls), 1)
        self.assertEqual(es.index_calls, [])

    def test_memory_content_sha256_skips_identical_and_writes_changed(self):
        # C4
        from migrate import write_memories

        rec = {"rid": "r1", "text": "hello memory", "certainty": 0.9, "created_at": 1793332023.0}
        expected_sha = hashlib.sha256(b"hello memory").hexdigest()

        def yd_transport(method, url, headers, body):
            return 200, {"conflicts": []}

        fresh_es = FakeES()
        write_memories(fresh_es, [rec], "chief-of-staff", yd_transport)
        self.assertEqual(len(fresh_es.index_calls), 1)
        self.assertEqual(
            fresh_es.index_calls[0][2]["metadata"]["content_sha256"], expected_sha
        )

        rerun_es = FakeES()
        rerun_es.get_impl = lambda idx, doc_id: {
            "_source": {"metadata": {"content_sha256": expected_sha}}
        }
        write_memories(rerun_es, [rec], "chief-of-staff", yd_transport)
        self.assertEqual(rerun_es.index_calls, [])

        changed_rec = dict(rec, text="updated memory")
        write_memories(rerun_es, [changed_rec], "chief-of-staff", yd_transport)
        self.assertEqual(len(rerun_es.index_calls), 1)
        self.assertEqual(
            rerun_es.index_calls[0][2]["metadata"]["content_sha256"],
            hashlib.sha256(b"updated memory").hexdigest(),
        )

    def test_parity_non_200_read_and_non_ok_upload_fail(self):
        # N3
        from migrate import _upload_report, run_parity

        with self.assertRaises(RuntimeError):
            run_parity(
                object(),
                "chief-of-staff:hermes:default",
                "chief-of-staff",
                lambda m, u, h, b: (500, None),
                recall=lambda *a, **kw: [],
            )
        with self.assertRaises(RuntimeError):
            _upload_report("report", lambda m, u, h, b: (200, {"status": "error"}))
        self.assertRaises(
            RuntimeError,
            lambda: _upload_report("report", lambda m, u, h, b: (500, {"status": "ok"})),
        )
        from migrate import _upload_report as upload_fn, requests_transport

        with patch(
            "requests.post",
            side_effect=[_resp(503), _resp(200, {"status": "ok"})],
        ) as post_mock:
            status, payload = upload_fn("report", requests_transport)
        self.assertEqual(status, 200)
        self.assertEqual(payload["status"], "ok")
        self.assertEqual(post_mock.call_count, 2)
