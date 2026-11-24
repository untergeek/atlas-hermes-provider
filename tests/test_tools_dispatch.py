"""acceptance #3: dispatch clamps include_catalog; schemas are memory + shared-doc tools."""

import unittest
from unittest.mock import patch

from atlas.tools import dispatch, tool_schemas


class ToolsDispatchTests(unittest.TestCase):
    def test_tool_schemas_three_in_order(self):
        # acceptance #3 (extended 2026-11-24: +2 shared-doc tools)
        schemas = tool_schemas()
        names = [item["function"]["name"] for item in schemas]
        self.assertEqual(names, ["recall_memory", "write_memory", "forget_memory", "recall_docs", "get_doc"])
        write_types = schemas[1]["function"]["parameters"]["properties"]["memory_type"]["enum"]
        self.assertEqual(write_types, ["semantic", "procedural"])
        recall_types = schemas[0]["function"]["parameters"]["properties"]["memory_types"]["items"]["enum"]
        forget_types = schemas[2]["function"]["parameters"]["properties"]["memory_type"]["enum"]
        self.assertEqual(recall_types, ["episodic", "semantic", "procedural"])
        self.assertEqual(forget_types, ["episodic", "semantic", "procedural"])
        fact_types = schemas[1]["function"]["parameters"]["properties"]["fact_type"]["enum"]
        self.assertEqual(fact_types, ["preference", "identity", "constraint", "world"])

    def test_dispatch_clamps_include_catalog(self):
        # acceptance #3
        recorded = []

        def fake_recall(*args, **kwargs):
            recorded.append((args, kwargs))
            return []

        with patch("atlas.tools.recall_memory", fake_recall):
            dispatch(
                object(),
                user_id="u",
                name="recall_memory",
                arguments={"query": "food allergies", "include_catalog": True},
            )

        self.assertEqual(len(recorded), 1)
        self.assertIs(recorded[0][1]["include_catalog"], False)
