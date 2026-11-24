"""Cross-user atlas_docs shared reads + version sync.

atlas_docs is a shared store: user_id is provenance only, never a filter.
Guard: orchestrator doc must be readable via engineer1 identity.
"""
import sys
import unittest
from pathlib import Path
from unittest.mock import MagicMock

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from atlas._version import __version__
from atlas.docs import get_atlas_doc, search_atlas_docs
from atlas.tools import dispatch, tool_schemas


class TestCrossUserDocs(unittest.TestCase):
    def setUp(self):
        self.es = MagicMock()

    def test_get_doc_no_user_filter(self):
        self.es.get.return_value = {
            "_source": {
                "document_id": "orchestrator-abc123",
                "user_id": "orchestrator",
                "text": "slice doc",
            }
        }
        # caller identity is engineer1 — must still hit
        out = dispatch(
            self.es, user_id="engineer1", name="get_doc",
            arguments={"document_id": "orchestrator-abc123"},
        )
        self.assertTrue(out["found"])
        self.assertEqual(out["doc"]["text"], "slice doc")
        # es.get called with id only, no user_id in query
        self.es.get.assert_called_once_with(index="atlas_docs", id="orchestrator-abc123")

    def test_search_docs_no_user_filter(self):
        self.es.search.return_value = {
            "hits": {"hits": [{"_id": "orchestrator-abc123", "_score": 1.0,
                                "_source": {"document_id": "orchestrator-abc123",
                                            "text": "slice doc", "user_id": "orchestrator"}}]}
        }
        out = dispatch(
            self.es, user_id="engineer2", name="recall_docs",
            arguments={"query": "slice doc", "k": 5},
        )
        self.assertEqual(out["count"], 1)
        # assert query body has no user_id term
        import json
        q = self.es.search.call_args.kwargs["query"]
        self.assertNotIn("user_id", json.dumps(q))

    def test_tool_schemas_include_docs(self):
        names = [t["function"]["name"] for t in tool_schemas()]
        self.assertIn("recall_docs", names)
        self.assertIn("get_doc", names)


class TestVersionSync(unittest.TestCase):
    def test_versions_match(self):
        import pathlib
        root = pathlib.Path(__file__).resolve().parent.parent
        pyproject = (root / "pyproject.toml").read_text()
        plugin = (root / "plugin.yaml").read_text()
        # extract version lines
        pv = next(l.split('"')[1] for l in pyproject.splitlines() if l.strip().startswith("version"))
        plv = next(l.split(":")[1].strip() for l in plugin.splitlines() if l.strip().startswith("version"))
        self.assertEqual(pv, __version__)
        self.assertEqual(plv, __version__)


if __name__ == "__main__":
    unittest.main()
