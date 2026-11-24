"""acceptance #1: CLI flags, dry-run default, neither-flag writes, limit print scope."""

import json
import os
import subprocess
import sys
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "migrate.py"
NS = "chief-of-staff:hermes:default"
FLAGS = ("--namespace", "--user-id", "--limit", "--dry-run", "--execute")
CONFIG_ENV = (
    "YANTRIKDB_URL",
    "YANTRIKDB_TOKEN",
    "ELASTICSEARCH_URL",
    "ELASTIC_API_KEY",
    "OPENVIKING_ENDPOINT",
    "OPENVIKING_API_KEY",
)


class Writer:
    def __init__(self):
        self.calls = []

    def __call__(self, records):
        self.calls.append(list(records))


class Transport:
    """Fake HTTP. GET /v1/records is 404; each recall returns the same 5 rids."""

    def __init__(self):
        self.calls = []

    def __call__(self, method, url, headers, body):
        self.calls.append(
            {"method": method, "url": url, "headers": dict(headers), "body": body}
        )
        if method == "GET":
            return 404, None
        results = [{"rid": "r%d" % i} for i in range(5)]
        return 200, {"results": results, "total": 5, "fallback": "fts5_keyword"}


def recall_calls(transport):
    return [call for call in transport.calls if call["method"] == "POST"]


class CliTests(unittest.TestCase):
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

    def _run(self, argv, transport, writer, floors=None):
        from migrate import main

        buf = StringIO()
        kwargs = {"transport": transport, "writer": writer}
        if floors is not None:
            kwargs["floors"] = floors
        with redirect_stdout(buf):
            rc = main(argv, **kwargs)
        return rc, json.loads(buf.getvalue()), transport, writer

    def test_help_lists_flags_without_env(self):
        # acceptance #1
        env = {"PATH": os.environ.get("PATH", "")}
        proc = subprocess.run(
            [sys.executable, str(SCRIPT), "--help"],
            cwd=str(ROOT),
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        for flag in FLAGS:
            self.assertIn(flag, proc.stdout)

    def test_neither_flag_writes_nothing(self):
        # acceptance #1
        rc, payload, _transport, writer = self._run(
            ["--namespace", NS, "--user-id", "chief-of-staff"],
            Transport(),
            Writer(),
        )
        self.assertEqual(rc, 0)
        self.assertEqual(writer.calls, [])
        self.assertEqual(payload["writes"], 0)

    def test_dry_run_defaults_true_and_execute_is_only_write(self):
        # acceptance #1
        from migrate import build_parser

        parsed = build_parser().parse_args(
            ["--namespace", NS, "--user-id", "chief-of-staff"]
        )
        self.assertIs(parsed.dry_run, True)
        self.assertIs(parsed.execute, False)
        rc, payload, _transport, writer = self._run(
            ["--namespace", NS, "--user-id", "chief-of-staff"],
            Transport(),
            Writer(),
        )
        self.assertEqual(rc, 0)
        self.assertIs(payload["dry-run"], True)
        self.assertEqual(writer.calls, [])
        rc, payload, _transport, writer = self._run(
            ["--namespace", NS, "--user-id", "chief-of-staff", "--execute"],
            Transport(),
            Writer(),
            floors={"rids": 5, "chars": 0, "occurrences": 0, "unique": 0},
        )
        self.assertEqual(rc, 0)
        self.assertEqual(len(writer.calls), 1)
        self.assertEqual(payload["writes"], 1)
        self.assertEqual([rec["rid"] for rec in writer.calls[0]], ["r0", "r1", "r2", "r3", "r4"])

    def test_limit_scopes_print_not_enumeration(self):
        # acceptance #1
        transport = Transport()
        rc, payload, _transport, writer = self._run(
            ["--namespace", NS, "--user-id", "chief-of-staff", "--limit", "2"],
            transport,
            Writer(),
        )
        self.assertEqual(rc, 0)
        self.assertEqual(len(recall_calls(transport)), 40)
        self.assertEqual(payload["preview"], ["r0", "r1"])
        self.assertEqual(payload["rids"], ["r0", "r1", "r2", "r3", "r4"])
        self.assertEqual(writer.calls, [])
