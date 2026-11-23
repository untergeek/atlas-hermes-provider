"""acceptance #3: init_memory creates the four indices and reruns clean."""

import unittest
from unittest.mock import patch

import init_memory

EXPECTED = (
    "atlas_memory_episodic",
    "atlas_memory_semantic",
    "atlas_memory_procedural",
    "atlas_memory_state",
)


class _Indices:
    def __init__(self, exists, log):
        self._exists = exists
        self.log = log

    def exists(self, *, index):
        self.log.append(("exists", index))
        return self._exists

    def create(self, *, index, body):
        self.log.append(("create", index, body))

    def put_mapping(self, *, index, body):
        self.log.append(("put_mapping", index, body))


class _ES:
    def __init__(self, exists, log):
        self.indices = _Indices(exists, log)


def _semantic_text(mapping):
    for prop in mapping["properties"].values():
        if prop.get("type") == "semantic_text":
            return prop
    return None


class InitMemoryTests(unittest.TestCase):
    def test_create_then_rerun_empty_mapping_diff(self):
        # acceptance #3
        first = []
        second = []

        with patch.object(init_memory, "verify_inference_endpoints", lambda es: None):
            with patch.object(init_memory, "get_es_client", return_value=_ES(False, first)):
                rc1 = init_memory.main()
            with patch.object(init_memory, "get_es_client", return_value=_ES(True, second)):
                rc2 = init_memory.main()

        self.assertEqual(rc1, 0)
        self.assertEqual(rc2, 0)

        created = [item for item in first if item[0] == "create"]
        self.assertEqual([item[1] for item in created], list(EXPECTED))
        self.assertFalse(any(item[1] == "atlas_catalog" for item in first))
        self.assertFalse(any(item[0] == "put_mapping" for item in first))

        for _op, index, body in created:
            if index == "atlas_memory_state":
                continue
            self.assertEqual(body["mappings"]["properties"]["user_id"]["type"], "keyword")

        semantic = next(body for op, index, body in created if index == "atlas_memory_semantic")
        field = _semantic_text(semantic["mappings"])
        self.assertIsNotNone(field)
        self.assertEqual(field["inference_id"], ".jina-embeddings-v5-text-small")  # type: ignore[index]

        updated = [item for item in second if item[0] == "put_mapping"]
        self.assertEqual([item[1] for item in updated], list(EXPECTED))
        self.assertFalse(any(item[0] == "create" for item in second))
        self.assertFalse(any(item[1] == "atlas_catalog" for item in second))
        for (_op, index, body), (_cop, _cindex, created_body) in zip(updated, created):
            self.assertEqual(body, created_body["mappings"])
