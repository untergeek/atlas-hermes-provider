"""acceptance #3: reference extraction, directory exclusion, short-form paths."""

import unittest

PINNED_RE = "viking://[^\\s\"')\\]}>]+"
PINNED_RSTRIP = "\"{}()[]<>\\\"'.,;:!?"


def _distribution_texts():
    repeats = (
        ("viking://resources/specs/2026-11-19-logstashagent-upgrade-agent-unit.md", 15),
        ("viking://resources/specs/2026-11-20-ocis-deploy-and-prove.v9.approved.md", 11),
        ("viking://resources/output/2026-11-21-ocis-r9-live-gates-prestate.md", 8),
    )
    directories = (
        "viking://resources/output/",
        "viking://user/chief-of-staff/memories/",
        "viking://resources/bots/queue/",
        "viking://resources/specs/",
        "viking://resources/findings/",
        "viking://resources/evidence/",
    )
    pool = []
    for uri, count in repeats:
        pool.extend([uri] * count)
    pool.extend(directories)
    pool.extend(["viking://resources/output/"] * 3)
    pool.extend("viking://resources/specs/u%d.md" % i for i in range(347))
    doubles = ["viking://resources/findings/d%d.md" % i for i in range(98)]
    pool.extend(doubles)
    pool.extend(doubles)
    sizes = (
        [1] * 56
        + [2] * 54
        + [3] * 24
        + [4] * 14
        + [5] * 7
        + [6] * 5
        + [7] * 3
        + [8]
        + [40, 28, 24, 22, 22, 22, 22, 20]
    )
    texts = []
    index = 0
    for size in sizes:
        texts.append(" ".join(pool[index : index + size]))
        index += size
    for i in range(139):
        texts[i] += " specs/short-%d.md" % i
    return texts


class RefTests(unittest.TestCase):
    def test_regex_rstrip_and_directory_exclusion(self):
        # acceptance #3
        from migrate import RSTRIP, URI_RE, extract_uris, ref_summary

        self.assertEqual(URI_RE.pattern, PINNED_RE)
        self.assertEqual(RSTRIP, PINNED_RSTRIP)
        text = (
            "see viking://resources/specs/a.md. "
            "(viking://resources/specs/b.md) "
            '"viking://resources/specs/c.md" '
            "viking://resources/specs/d.md{ "
            "viking://resources/output/ "
            "viking://resources/specs/keep.md"
        )
        self.assertEqual(
            extract_uris(text),
            [
                "viking://resources/specs/a.md",
                "viking://resources/specs/b.md",
                "viking://resources/specs/c.md",
                "viking://resources/specs/d.md",
                "viking://resources/output/",
                "viking://resources/specs/keep.md",
            ],
        )
        summary = ref_summary([text + " specs/local.md"])
        self.assertNotIn("viking://resources/output/", summary["copied"])
        self.assertIn("viking://resources/specs/keep.md", summary["copied"])
        self.assertEqual(summary["short_form"], 1)
        self.assertNotIn("specs/local.md", summary["copied"])

    def test_finding_distribution(self):
        # acceptance #3
        from migrate import ref_summary

        texts = _distribution_texts()
        summary = ref_summary(texts)
        self.assertEqual(len(texts), 172)
        self.assertEqual(summary["occurrences"], 586)
        self.assertEqual(summary["unique"], 454)
        self.assertEqual(summary["memories"], 172)
        self.assertEqual(summary["short_form"], 139)
        self.assertEqual(len(summary["copied"]), 448)
        self.assertTrue(all(not uri.endswith("/") for uri in summary["copied"]))
        self.assertNotIn("viking://resources/output/", summary["copied"])
        self.assertIn(
            "viking://resources/specs/2026-11-19-logstashagent-upgrade-agent-unit.md",
            summary["copied"],
        )
