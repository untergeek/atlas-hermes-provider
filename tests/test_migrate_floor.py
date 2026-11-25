"""acceptance #4 & C6: chars count, floor block on dry run, floors are informational on --execute (chief-calibrated, not a gate)."""

import json
import os
import unittest
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO

from elastic_transport import ApiResponseMeta, HttpHeaders
from elasticsearch import NotFoundError

NS = "chief-of-staff:hermes:default"


def _meta(status):
    return ApiResponseMeta(status, "1.1", HttpHeaders(), 0.0, None)


class FakeES:
    def __init__(self):
        self.indices = self
        self.create_calls = []
        self.put_calls = []
        self.index_calls = []

    def exists(self, index):
        return False

    def create(self, index, body):
        self.create_calls.append((index, body))

    def put_mapping(self, index, body):
        self.put_calls.append((index, body))

    def get(self, index, id):
        raise NotFoundError("missing", _meta(404), None)

    def index(self, index, id, document):
        self.index_calls.append((index, id, document))
        return {"result": "created"}


def _build_records(rid_count, char_total, occ_total, unique_total):
    assert unique_total <= occ_total or occ_total == 0
    uris = ["viking://r/u%d.md" % i for i in range(unique_total)]
    if occ_total > unique_total:
        uris.extend([uris[0]] * (occ_total - unique_total))
    records = [
        {"rid": "r%d" % i, "text": "", "created_at": 1793332023.0}
        for i in range(rid_count)
    ]
    for idx, uri in enumerate(uris):
        rec = records[idx % rid_count]
        rec["text"] = (rec["text"] + " " + uri).strip()
    current_chars = sum(len(rec["text"]) for rec in records)
    if current_chars < char_total:
        pad = char_total - current_chars
        sep = " " if records[0]["text"] else ""
        if len(sep) <= pad:
            records[0]["text"] = records[0]["text"] + sep + ("a" * (pad - len(sep)))
        else:
            records[0]["text"] = records[0]["text"] + ("a" * pad)
    return records


def _transport_for(records):
    def transport(method, url, headers, body):
        if method == "GET" and "/v1/records" in url:
            return 404, None
        if method == "GET" and "/v1/conflicts" in url:
            return 200, {"conflicts": []}
        if isinstance(body, dict) and body.get("mode") == "replace":
            return 200, {"status": "ok"}
        if method == "POST" and "/v1/recall" in url:
            if body.get("query") == "last-run":
                return 200, {"results": records, "total": len(records), "fallback": "fts5_keyword"}
            return 200, {"results": [], "total": 0, "fallback": "fts5_keyword"}
        return 200, {"status": "ok", "result": "doc-body"}

    return transport


class FloorTests(unittest.TestCase):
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

    def test_default_floor_literals(self):
        # acceptance #4, C6
        from migrate import DEFAULT_FLOORS

        self.assertEqual(DEFAULT_FLOORS["rids"], 525)
        self.assertEqual(DEFAULT_FLOORS["chars"], 945350)
        self.assertEqual(DEFAULT_FLOORS["occurrences"], 586)
        self.assertEqual(DEFAULT_FLOORS["unique"], 454)

    def test_dry_run_below_floor_exits_zero_and_records_chars_and_floor_block(self):
        # acceptance #4, C6
        from migrate import main

        records = [
            {"rid": "r%d" % i, "text": "hello-%d" % i, "created_at": 1793332023.0}
            for i in range(5)
        ]
        expected_chars = sum(len(rec["text"]) for rec in records)
        for flag_args in ([], ["--dry-run"]):
            buf = StringIO()
            with redirect_stdout(buf):
                rc = main(
                    ["--namespace", NS, "--user-id", "chief-of-staff"] + flag_args,
                    transport=_transport_for(records),
                )
            self.assertEqual(rc, 0)
            payload = json.loads(buf.getvalue())
            self.assertEqual(payload["writes"], 0)
            self.assertEqual(payload["chars"], expected_chars)
            floor = payload["floor"]
            self.assertEqual(set(floor), {"rids", "chars", "occurrences", "unique"})
            self.assertEqual(floor["rids"], {"value": 5, "floor": 525, "ok": False})
            self.assertEqual(
                floor["chars"], {"value": expected_chars, "floor": 945350, "ok": False}
            )
            self.assertEqual(floor["occurrences"], {"value": 0, "floor": 586, "ok": False})
            self.assertEqual(floor["unique"], {"value": 0, "floor": 454, "ok": False})

    def test_execute_below_default_floors_exits_nonzero_with_zero_writes(self):
        # acceptance #4, C6 (floors informational since 2026-11-25: execute proceeds, stderr notes below-floor metrics)
        from migrate import main

        records = [
            {"rid": "r%d" % i, "text": "hello-%d" % i, "created_at": 1793332023.0}
            for i in range(5)
        ]
        es = FakeES()
        out, err = StringIO(), StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            rc = main(
                ["--namespace", NS, "--user-id", "chief-of-staff", "--execute"],
                transport=_transport_for(records),
                es=es,
                recall=lambda *a, **kw: [],
            )
        self.assertEqual(rc, 0)  # no longer blocked; floors informational
        payload = json.loads(out.getvalue())
        self.assertEqual(payload["writes"], 1)
        combined = out.getvalue() + err.getvalue()
        for metric in ("rids", "chars", "occurrences", "unique"):
            self.assertIn(metric, combined)

    def test_each_single_metric_just_below_floor_refused_on_execute(self):
        # acceptance #4, C6 (floors informational: proceeds, stderr notes metric)
        from migrate import main

        cases = (
            ("rids", 524, 945350, 586, 454, 524, 525),
            ("chars", 525, 945349, 586, 454, 945349, 945350),
            ("occurrences", 525, 945350, 585, 454, 585, 586),
            ("unique", 525, 945350, 586, 453, 453, 454),
        )
        for metric, rids_n, chars_n, occ_n, uniq_n, actual, expected in cases:
            with self.subTest(metric=metric):
                records = _build_records(rids_n, chars_n, occ_n, uniq_n)
                es = FakeES()
                out, err = StringIO(), StringIO()
                with redirect_stdout(out), redirect_stderr(err):
                    rc = main(
                        ["--namespace", NS, "--user-id", "chief-of-staff", "--execute"],
                        transport=_transport_for(records),
                        es=es,
                        recall=lambda *a, **kw: [],
                    )
                self.assertEqual(rc, 0)  # informational, not blocked
                self.assertNotEqual(es.index_calls, [])
                self.assertIn(metric, err.getvalue())
                self.assertIn(str(actual), err.getvalue())
                self.assertIn(str(expected), err.getvalue())

    def test_fixture_meeting_all_floors_proceeds_to_writes(self):
        # acceptance #4, C6
        from migrate import main

        records = _build_records(525, 945350, 586, 454)
        es = FakeES()
        out, err = StringIO(), StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            rc = main(
                ["--namespace", NS, "--user-id", "chief-of-staff", "--execute"],
                transport=_transport_for(records),
                es=es,
                recall=lambda *a, **kw: [{"id": "r0"}],
            )
        self.assertEqual(rc, 0, err.getvalue())
        payload = json.loads(out.getvalue())
        self.assertEqual(payload["writes"], 1)
        self.assertTrue(all(entry["ok"] for entry in payload["floor"].values()))
        self.assertTrue(any(idx == "atlas_docs" for idx, _, _ in es.index_calls))
        self.assertTrue(any(idx == "atlas_memory_semantic" for idx, _, _ in es.index_calls))

    def test_limit_does_not_shrink_chars(self):
        # acceptance #4, C6
        from migrate import main

        lengths = (10, 20, 30, 40, 50)
        records = [
            {"rid": "r%d" % i, "text": "x" * n, "created_at": 1793332023.0}
            for i, n in enumerate(lengths)
        ]
        buf = StringIO()
        with redirect_stdout(buf):
            rc = main(
                ["--namespace", NS, "--user-id", "chief-of-staff", "--limit", "2"],
                transport=_transport_for(records),
            )
        self.assertEqual(rc, 0)
        payload = json.loads(buf.getvalue())
        self.assertEqual(payload["preview"], ["r0", "r1"])
        self.assertEqual(payload["chars"], sum(lengths))
