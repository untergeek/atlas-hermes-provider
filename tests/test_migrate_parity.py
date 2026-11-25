"""acceptance #7: parity hit-rate, Spearman, p50, regression list, report body."""

import statistics
import unittest
from unittest.mock import patch

QUERIES = (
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
)
RATES = (0.0, 0.3, 0.5, 0.5, 0.9) + (1.0,) * 10


def _rows():
    rows = []
    for query, rate in zip(QUERIES, RATES):
        rows.append(
            {
                "query": query,
                "hit_rate": rate,
                "yantrikdb_ms": 10.0,
                "atlas_ms": 20.0,
            }
        )
    return rows


class ParityTests(unittest.TestCase):
    def test_hit_rate(self):
        # acceptance #7
        from migrate import hit_rate

        shared = ["id%d" % i for i in range(7)]
        self.assertEqual(hit_rate(shared, list(shared)), 0.7)
        self.assertEqual(hit_rate(["a", "b"], ["c", "d"]), 0.0)
        same = ["id%d" % i for i in range(10)]
        self.assertEqual(hit_rate(same, list(same)), 1.0)

    def test_spearman(self):
        # acceptance #7
        from migrate import spearman

        self.assertEqual(
            spearman(["a", "b", "c", "x"], ["z", "a", "b", "c"]),
            1.0,
        )
        self.assertEqual(
            spearman(["a", "b", "c", "x"], ["c", "b", "a", "y"]),
            -1.0,
        )
        self.assertIsNone(spearman(["a", "x"], ["a", "y"]))
        self.assertIsNone(spearman(["x"], ["y"]))
        tied = spearman(
            [("a", 1.0), ("b", 1.0), ("c", 0.2)],
            [("a", 0.9), ("b", 0.4), ("c", 0.1)],
        )
        self.assertIsInstance(tied, float)

    def test_p50_each_side(self):
        # acceptance #7
        from migrate import latency_p50

        odd = latency_p50([1.0, 2.0, 100.0], [4.0, 9.0, 9.0])
        self.assertEqual(odd["yantrikdb_ms"], statistics.median([1.0, 2.0, 100.0]))
        self.assertEqual(odd["atlas_ms"], statistics.median([4.0, 9.0, 9.0]))
        even = latency_p50([1.0, 2.0, 3.0, 4.0], [10.0, 20.0, 30.0, 100.0])
        self.assertEqual(
            even["yantrikdb_ms"], statistics.median([1.0, 2.0, 3.0, 4.0])
        )
        self.assertEqual(
            even["atlas_ms"], statistics.median([10.0, 20.0, 30.0, 100.0])
        )

    def test_regression_and_mean(self):
        # acceptance #7
        from migrate import mean_hit_rate, regression_queries

        rows = _rows()
        self.assertEqual(
            regression_queries(rows),
            [("last-run", 0.0), ("memory", 0.3)],
        )
        self.assertEqual(mean_hit_rate([row["hit_rate"] for row in rows]), sum(RATES) / 15)

    def test_report_body_is_pure(self):
        # acceptance #7
        from migrate import PARITY_QUERIES, build_parity_report

        self.assertEqual(PARITY_QUERIES, QUERIES)
        with patch("requests.get", side_effect=AssertionError("transport")), patch(
            "requests.post", side_effect=AssertionError("transport")
        ), patch("urllib.request.urlopen", side_effect=AssertionError("transport")):
            report = build_parity_report({"queries": _rows()})
        for query in QUERIES:
            self.assertIn(query, report)
        self.assertIn(format(sum(RATES) / 15, ".4f"), report)
        section = report.split("regression list", 1)[1]
        self.assertIn("last-run", section)
        self.assertIn("memory", section)
        self.assertNotIn("session", section)
        self.assertNotIn("finding", section)

    def test_run_parity_fifteen_pairs(self):
        # acceptance #7
        from migrate import PARITY_QUERIES, run_parity

        yd_calls = []
        atlas_calls = []

        def transport(method, url, headers, body):
            yd_calls.append({"method": method, "url": url, "headers": headers, "body": body})
            query = body["query"]
            if query == "last-run":
                results = [{"rid": "only-ydb"}]
            elif query == "memory":
                results = [{"rid": "a"}, {"rid": "x"}]
            elif query == "session":
                results = [{"rid": "a"}, {"rid": "b"}]
            else:
                results = [{"rid": "z"}]
            return 200, {"results": results, "total": len(results), "fallback": "fts5_keyword"}

        def recall(es, query, user_id, k):
            atlas_calls.append({"query": query, "user_id": user_id, "k": k})
            if query == "last-run":
                ids = ["only-atlas"]
            elif query == "memory":
                ids = ["a", "y"]
            elif query == "session":
                ids = ["a", "b"]
            else:
                ids = ["z"]
            return [{"id": item} for item in ids]

        os_environ_url = "http://ydb.test"
        import os

        saved = os.environ.get("YANTRIKDB_URL"), os.environ.get("YANTRIKDB_TOKEN")
        os.environ["YANTRIKDB_URL"] = os_environ_url
        os.environ["YANTRIKDB_TOKEN"] = "ydb-token"
        try:
            metrics = run_parity(object(), "chief-of-staff:hermes:default", "chief-of-staff", transport, recall)
        finally:
            for key, value in zip(("YANTRIKDB_URL", "YANTRIKDB_TOKEN"), saved):
                if value is None:
                    os.environ.pop(key, None)
                else:
                    os.environ[key] = value
        self.assertEqual(len(yd_calls), 15)
        self.assertEqual(len(atlas_calls), 15)
        self.assertEqual([call["body"]["query"] for call in yd_calls], list(PARITY_QUERIES))
        self.assertEqual([call["query"] for call in atlas_calls], list(PARITY_QUERIES))
        self.assertTrue(all(call["body"]["top_k"] == 10 for call in yd_calls))
        self.assertTrue(all(call["k"] == 10 for call in atlas_calls))
        self.assertTrue(all(call["user_id"] == "chief-of-staff" for call in atlas_calls))
        self.assertTrue(
            all(call["body"]["namespace"] == "chief-of-staff:hermes:default" for call in yd_calls)
        )
        row = metrics["queries"][0]
        self.assertTrue(
            {"query", "yantrikdb_rids", "atlas_ids", "hit_rate", "spearman", "yantrikdb_ms", "atlas_ms"}
            <= set(row)
        )
        by_query = {item["query"]: item for item in metrics["queries"]}
        self.assertIsNone(by_query["last-run"]["spearman"])
        self.assertIsNone(by_query["memory"]["spearman"])
        self.assertIsInstance(by_query["session"]["spearman"], float)
        self.assertIsInstance(by_query["last-run"]["yantrikdb_ms"], float)
        self.assertIsInstance(by_query["last-run"]["atlas_ms"], float)
        from migrate import build_parity_report

        report = build_parity_report(metrics)
        self.assertTrue(self._query_line(report, "last-run").endswith("None"))
        self.assertTrue(self._query_line(report, "memory").endswith("None"))
        self.assertIn("1.0000", self._query_line(report, "session"))
        self.assertIn(
            format(statistics.median([item["yantrikdb_ms"] for item in metrics["queries"]]), ".4f"),
            report,
        )
        self.assertIn(
            format(statistics.median([item["atlas_ms"] for item in metrics["queries"]]), ".4f"),
            report,
        )

    def _query_line(self, report, query):
        return next(line for line in report.splitlines() if line.startswith(query + " "))

    def test_execute_uploads_after_writes_and_dry_run_does_not(self):
        # acceptance #7
        import os
        from io import StringIO
        from contextlib import redirect_stdout

        from migrate import main

        order = []
        uploads = []

        def transport(method, url, headers, body):
            if method == "GET" and "/v1/records" in url:
                return 404, None
            if method == "GET" and "/v1/conflicts" in url:
                return 200, {"conflicts": []}
            if isinstance(body, dict) and body.get("mode") == "replace":
                order.append("upload")
                uploads.append({"url": url, "headers": headers, "body": body})
                return 200, {"status": "ok"}
            if method == "POST":
                return 200, {
                    "results": [{"rid": "r1", "text": "hello", "created_at": 1793332023.415856}],
                    "total": 1,
                    "fallback": "fts5_keyword",
                }
            return 200, {}

        def recall(es, query, user_id, k):
            return [{"id": "r1"}]

        class ES:
            def __init__(self):
                self.indices = self
                self.index_calls = []

            def exists(self, index):
                return False

            def create(self, index, body):
                return None

            def get(self, index, id):
                return {"_source": {"metadata": {"content_sha256": "stale"}}}

            def index(self, index, id, document):
                self.index_calls.append(index)
                order.append(index)
                return {"result": "created"}

        saved = {
            key: os.environ.get(key)
            for key in ("YANTRIKDB_URL", "YANTRIKDB_TOKEN", "OPENVIKING_ENDPOINT", "OPENVIKING_API_KEY")
        }
        os.environ["YANTRIKDB_URL"] = "http://ydb.test"
        os.environ["YANTRIKDB_TOKEN"] = "ydb-token"
        os.environ["OPENVIKING_ENDPOINT"] = "http://ov.test"
        os.environ["OPENVIKING_API_KEY"] = "ov-token"
        try:
            es = ES()
            buf = StringIO()
            with redirect_stdout(buf):
                rc = main(
                    ["--namespace", "chief-of-staff:hermes:default", "--user-id", "chief-of-staff", "--execute"],
                    transport=transport,
                    es=es,
                    recall=recall,
                    floors={"rids": 1, "chars": 5, "occurrences": 0, "unique": 0},
                )
            self.assertEqual(rc, 0)
            self.assertEqual(len(uploads), 1)
            self.assertEqual(
                uploads[0]["body"]["uri"],
                "viking://resources/work/2026-11-23-yantrikdb-atlas-migration-parity-chief-of-staff.md",
            )
            self.assertEqual(uploads[0]["body"]["mode"], "replace")
            self.assertTrue(uploads[0]["url"].endswith("/api/v1/content/write"))
            self.assertEqual(uploads[0]["headers"]["Authorization"], "Bearer ov-token")
            self.assertIn("mean hit-rate", uploads[0]["body"]["content"])
            last_memory = max(i for i, item in enumerate(order) if item == "atlas_memory_semantic")
            self.assertLess(last_memory, order.index("upload"))
            uploads.clear()
            order.clear()
            dry = ES()
            with redirect_stdout(StringIO()):
                main(
                    ["--namespace", "chief-of-staff:hermes:default", "--user-id", "chief-of-staff"],
                    transport=transport,
                    es=dry,
                    recall=recall,
                    writer=lambda records: order.append("writer"),
                )
            self.assertEqual(uploads, [])
            self.assertEqual(dry.index_calls, [])
            self.assertNotIn("writer", order)
        finally:
            for key, value in saved.items():
                if value is None:
                    os.environ.pop(key, None)
                else:
                    os.environ[key] = value
