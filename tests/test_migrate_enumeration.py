"""acceptance #2: 40-term recall union, rid dedupe, 404 fallback, plateau."""

import json
import os
import unittest
from contextlib import redirect_stdout
from io import StringIO
from urllib.parse import parse_qs, urlparse

NS = "chief-of-staff:hermes:default"
TERMS = (
    "last-run",
    "memory",
    "session",
    "finding",
    "Hermes",
    "agent",
    "spec",
    "project",
    "viking",
    "research",
    "migration",
    "approval",
    "reviewer",
    "oCIS",
    "Velero",
    "evidence",
    "task",
    "status",
    "running",
    "completed",
    "home",
    "ubuntu",
    "output",
    "json",
    "cache",
    "scratch",
    "resources",
    "exit",
    "code",
    "chief",
    "important",
    "background",
    "process",
    "command",
    "input",
    "only",
    "review",
    "logs",
    "results",
    "approved",
)
CONFIG_ENV = ("YANTRIKDB_URL", "YANTRIKDB_TOKEN")


class Transport:
    def __init__(self, by_term, records_status=404):
        self.calls = []
        self.by_term = by_term
        self.records_status = records_status

    def __call__(self, method, url, headers, body):
        self.calls.append(
            {"method": method, "url": url, "headers": dict(headers), "body": body}
        )
        if method == "GET":
            return self.records_status, None
        results = [{"rid": rid} for rid in self.by_term.get(body["query"], ())]
        return 200, {"results": results, "total": len(results), "fallback": "fts5_keyword"}


def recall_calls(transport):
    return [call for call in transport.calls if call["method"] == "POST"]


class EnumerationTests(unittest.TestCase):
    def setUp(self):
        self._saved = {key: os.environ.get(key) for key in CONFIG_ENV}
        os.environ["YANTRIKDB_URL"] = "http://ydb.test"
        os.environ["YANTRIKDB_TOKEN"] = "test-token"

    def tearDown(self):
        for key, value in self._saved.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value

    def _run(self, by_term):
        from migrate import main

        transport = Transport(by_term)
        buf = StringIO()
        with redirect_stdout(buf):
            rc = main(
                ["--namespace", NS, "--user-id", "chief-of-staff"],
                transport=transport,
                writer=lambda records: None,
            )
        return rc, json.loads(buf.getvalue()), transport

    def test_recall_union_order_namespace_topk_and_dedupe(self):
        # acceptance #2
        by_term = {"last-run": ("a", "b"), "memory": ("b", "c")}
        rc, payload, transport = self._run(by_term)
        self.assertEqual(rc, 0)
        self.assertEqual(transport.calls[0]["method"], "GET")
        records_url = urlparse(transport.calls[0]["url"])
        self.assertEqual(records_url.path, "/v1/records")
        self.assertEqual(parse_qs(records_url.query)["namespace"], [NS])
        posts = recall_calls(transport)
        self.assertEqual(len(posts), 40)
        self.assertEqual([call["body"]["query"] for call in posts], list(TERMS))
        for call in posts:
            self.assertEqual(
                call["body"],
                {"query": call["body"]["query"], "namespace": NS, "top_k": 50},
            )
            self.assertEqual(call["headers"]["Authorization"], "Bearer test-token")
            self.assertEqual(urlparse(call["url"]).path, "/v1/recall")
        self.assertEqual(payload["rids"], ["a", "b", "c"])
        self.assertEqual(payload["new_rids"], [2, 1] + [0] * 38)
        self.assertIs(payload["plateau"], True)
        self.assertEqual(payload["records_fallback"], "recall_union")

    def test_terms_match_pinned_40_order(self):
        # acceptance #2: TERMS order in migrate.py equals the 40-term pinned list
        from migrate import TERMS as MODULE_TERMS

        self.assertEqual(list(MODULE_TERMS), list(TERMS))
        self.assertEqual(len(TERMS), 40)

    def test_plateau_false_when_final_term_adds_ten(self):
        # acceptance #2
        by_term = {TERMS[-1]: tuple("t%d" % i for i in range(10))}
        rc, payload, transport = self._run(by_term)
        self.assertEqual(rc, 0)
        self.assertEqual(len(recall_calls(transport)), 40)
        self.assertEqual(payload["new_rids"][-1], 10)
        self.assertIs(payload["plateau"], False)
