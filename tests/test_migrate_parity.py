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
