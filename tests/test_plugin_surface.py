"""acceptance #1 and acceptance #8: plugin discovered, not enabled, cutover stays off."""

import os
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CONFIG_BYTES = b"memory:\n  provider: yantrikdb\n"


class PluginSurfaceTests(unittest.TestCase):
    def test_discovered_not_enabled_and_provider_unchanged(self):
        # acceptance #1
        # acceptance #8
        hermes = shutil.which("hermes")
        if not hermes:
            self.skipTest("hermes binary absent")
        with tempfile.TemporaryDirectory() as tmp:
            home = Path(tmp)
            plugin = home / "plugins" / "atlas_hermes"
            plugin.mkdir(parents=True)
            config = home / "config.yaml"
            config.write_bytes(CONFIG_BYTES)
            before = config.read_bytes()
            for name in ("provider.py", "plugin.yaml", "__init__.py"):
                shutil.copy2(ROOT / name, plugin / name)
            shutil.copytree(
                ROOT / "atlas",
                plugin / "atlas",
                ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
            )
            env = os.environ.copy()
            env["HERMES_HOME"] = str(home)
            env["ELASTICSEARCH_URL"] = "http://127.0.0.1:9200"
            env["ELASTIC_API_KEY"] = "test-key"
            env.pop("PYTHONPATH", None)
            listed = subprocess.run(
                [hermes, "plugins", "list", "--plain"],
                capture_output=True,
                text=True,
                env=env,
                timeout=120,
            )
            status = subprocess.run(
                [hermes, "memory", "status"],
                capture_output=True,
                text=True,
                env=env,
                timeout=120,
            )
            after = config.read_bytes()
        self.assertEqual(listed.returncode, 0, listed.stderr)
        self.assertEqual(status.returncode, 0, status.stderr)
        rows = [line for line in listed.stdout.splitlines() if "atlas_hermes" in line]
        self.assertEqual(rows, ["not enabled  user     0.2.2    atlas_hermes"])
        self.assertIn("not enabled", rows[0])
        self.assertIn("user", rows[0])
        self.assertIn("Provider:  yantrikdb", status.stdout)
        self.assertNotIn("(none — built-in only)", status.stdout)
        installed = status.stdout.split("Installed plugins:", 1)
        self.assertEqual(len(installed), 2, status.stdout)
        atlas_rows = [line for line in installed[1].splitlines() if "atlas_hermes" in line]
        self.assertTrue(atlas_rows, status.stdout)
        self.assertNotIn("← active", atlas_rows[0])
        self.assertEqual(before, after)
        self.assertEqual(after, CONFIG_BYTES)
