"""acceptance #2: MemoryProvider lifecycle and config, no chat."""

import json
import os
import sys
import types
import unittest
from abc import ABC, abstractmethod
from unittest.mock import patch


def _install_agent_stub() -> None:
    if "agent.memory_provider" in sys.modules and hasattr(sys.modules["agent.memory_provider"], "MemoryProvider"):
        return

    class MemoryProvider(ABC):
        @property
        @abstractmethod
        def name(self):
            raise NotImplementedError

        @abstractmethod
        def is_available(self):
            raise NotImplementedError

        @abstractmethod
        def initialize(self, session_id, **kwargs):
            raise NotImplementedError

        @abstractmethod
        def get_tool_schemas(self):
            raise NotImplementedError

        def save_config(self, values, hermes_home):
            return None

    def spawn_context_thread(*args, **kwargs):
        raise AssertionError("spawn_context_thread was not patched")

    agent = sys.modules.get("agent") or types.ModuleType("agent")
    memory_provider = types.ModuleType("agent.memory_provider")
    memory_provider.MemoryProvider = MemoryProvider
    memory_provider.spawn_context_thread = spawn_context_thread
    agent.memory_provider = memory_provider
    sys.modules["agent"] = agent
    sys.modules["agent.memory_provider"] = memory_provider


_install_agent_stub()

from provider import AtlasHermesMemoryProvider  # noqa: E402


class ProviderUnitTests(unittest.TestCase):
    def test_is_available_requires_url_and_key(self):
        # acceptance #2
        provider = AtlasHermesMemoryProvider()
        with patch.dict(os.environ, {"ELASTICSEARCH_URL": "http://es", "ELASTIC_API_KEY": "k"}):
            self.assertTrue(provider.is_available())
        with patch.dict(os.environ, {"ELASTICSEARCH_URL": "http://es"}, clear=False):
            os.environ.pop("ELASTIC_API_KEY", None)
            self.assertFalse(provider.is_available())
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("ELASTICSEARCH_URL", None)
            os.environ.pop("ELASTIC_API_KEY", None)
            self.assertFalse(provider.is_available())

    def test_initialize_precedence(self):
        # acceptance #2
        seen = []

        def fake_es(*args, **kwargs):
            seen.append(kwargs)
            return object()

        with patch.dict(
            os.environ,
            {
                "ELASTICSEARCH_URL": "http://es.example",
                "ELASTIC_API_KEY": "key-a",
                "USER_ID_DEFAULT": "from-env",
            },
        ):
            with patch("elasticsearch.Elasticsearch", fake_es):
                kw = AtlasHermesMemoryProvider()
                kw.initialize("sess", user_id="from-kwargs")
                env = AtlasHermesMemoryProvider()
                env.initialize("sess")
                os.environ.pop("USER_ID_DEFAULT")
                fallback = AtlasHermesMemoryProvider()
                fallback.initialize("sess")
        self.assertEqual(kw._user_id, "from-kwargs")
        self.assertEqual(env._user_id, "from-env")
        self.assertEqual(fallback._user_id, "default")
        self.assertEqual(seen[0], seen[1])
        self.assertEqual(seen[1]["hosts"], ["http://es.example"])
        self.assertEqual(seen[1]["api_key"], "key-a")

    def test_swap_user_id_default_leaves_other_config(self):
        # acceptance #2
        provider = AtlasHermesMemoryProvider()
        before = provider.get_config_schema()
        seen = []

        def fake_es(*args, **kwargs):
            seen.append(dict(kwargs))
            return object()

        with patch.dict(
            os.environ,
            {
                "ELASTICSEARCH_URL": "http://es.example",
                "ELASTIC_API_KEY": "key-a",
                "USER_ID_DEFAULT": "alice",
            },
        ):
            with patch("elasticsearch.Elasticsearch", fake_es):
                first = AtlasHermesMemoryProvider()
                first.initialize("sess")
                os.environ["USER_ID_DEFAULT"] = "bob"
                second = AtlasHermesMemoryProvider()
                second.initialize("sess")
                after = second.get_config_schema()
        self.assertEqual(first._user_id, "alice")
        self.assertEqual(second._user_id, "bob")
        self.assertEqual(seen[0], seen[1])
        self.assertEqual(before, after)
        others_before = [field for field in before if field["key"] != "user_id_default"]
        others_after = [field for field in after if field["key"] != "user_id_default"]
        self.assertEqual(others_before, others_after)

    def test_prefetch_formats_stubbed_hit(self):
        # acceptance #2
        recorded = []

        def fake_recall(*args, **kwargs):
            recorded.append((args, kwargs))
            return [{"id": "h1", "source": {"text": "stub-hit-text"}}]

        provider = AtlasHermesMemoryProvider()
        provider._es = object()
        provider._user_id = "u"
        with patch("atlas.memory.operations.recall_memory", fake_recall):
            text = provider.prefetch("food allergies", session_id="sess")
        self.assertEqual(len(recorded), 1)
        self.assertEqual(recorded[0][1]["query"], "food allergies")
        self.assertEqual(recorded[0][1]["user_id"], "u")
        self.assertIs(recorded[0][1]["include_catalog"], False)
        self.assertIn("stub-hit-text", text)

    def test_sync_turn_user_only_then_consolidate(self):
        # acceptance #2
        spawned = []
        order = []

        def fake_spawn(target, *, name, daemon=True, args=(), kwargs=None):
            spawned.append((name, kwargs))

            class _Thread:
                def start(self):
                    target(*args, **(kwargs or {}))

            return _Thread()

        def fake_write(*args, **kwargs):
            order.append(("write", kwargs))
            return {"id": "ep1"}

        def fake_consolidate(*args, **kwargs):
            order.append(("consolidate", kwargs))
            return {}

        provider = AtlasHermesMemoryProvider()
        provider._es = object()
        provider._user_id = "u"
        with patch("agent.memory_provider.spawn_context_thread", fake_spawn):
            with patch("atlas.memory.operations.write_memory", fake_write):
                with patch("atlas.consolidate.consolidate", fake_consolidate):
                    provider.sync_turn("user said this", "assistant said that", session_id="sess")
        self.assertEqual(spawned[0][0], "atlas_hermes_sync")
        self.assertEqual(spawned[0][1]["user_content"], "user said this")
        self.assertEqual([item[0] for item in order], ["write", "consolidate"])
        self.assertEqual(order[0][1]["memory_type"], "episodic")
        self.assertEqual(order[0][1]["text"], "user said this")
        self.assertEqual(order[0][1]["role"], "user")
        self.assertNotIn("assistant said that", str(order))

    def test_handle_tool_call_returns_json(self):
        # acceptance #2
        recorded = []

        def fake_dispatch(*args, **kwargs):
            recorded.append((args, kwargs))
            return {"hits": [], "count": 0}

        provider = AtlasHermesMemoryProvider()
        provider._es = object()
        provider._user_id = "u"
        with patch("atlas.tools.dispatch", fake_dispatch):
            raw = provider.handle_tool_call("recall_memory", {"query": "q"})
        self.assertEqual(len(recorded), 1)
        self.assertIsInstance(raw, str)
        self.assertEqual(json.loads(raw), {"hits": [], "count": 0})

    def test_config_schema_env_var_on_every_field(self):
        # acceptance #2
        schema = AtlasHermesMemoryProvider().get_config_schema()
        by_key = {field["key"]: field for field in schema}
        self.assertEqual(
            set(by_key),
            {"elasticsearch_url", "elasticsearch_api_key", "user_id_default"},
        )
        for field in schema:
            self.assertIn("env_var", field)
            self.assertTrue(field["env_var"])
        self.assertEqual(by_key["elasticsearch_url"]["env_var"], "ELASTICSEARCH_URL")
        self.assertEqual(by_key["elasticsearch_api_key"]["env_var"], "ELASTIC_API_KEY")
        self.assertTrue(by_key["elasticsearch_api_key"]["secret"])
        self.assertEqual(by_key["user_id_default"]["env_var"], "USER_ID_DEFAULT")

    def test_get_tool_schemas_three_atlas_tools(self):
        # acceptance #1 (extended 2026-11-24: +2 shared-doc tools)
        from atlas.tools import tool_schemas

        schemas = AtlasHermesMemoryProvider().get_tool_schemas()
        self.assertEqual(schemas, tool_schemas())
        names = [item["function"]["name"] for item in schemas]
        self.assertEqual(names, ["recall_memory", "write_memory", "forget_memory", "recall_docs", "get_doc"])
