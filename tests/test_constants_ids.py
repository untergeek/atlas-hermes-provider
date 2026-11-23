"""acceptance #3: pinned EIS inference ids."""

import unittest

from atlas.memory.constants import (
    EMBEDDING_INFERENCE_ID,
    LLM_INFERENCE_ID,
    LLM_INFERENCE_ID_FAST,
    RERANKER_INFERENCE_ID,
)


class ConstantsIdTests(unittest.TestCase):
    def test_pinned_inference_ids(self):
        # acceptance #3
        self.assertEqual(EMBEDDING_INFERENCE_ID, ".jina-embeddings-v5-text-small")
        self.assertEqual(RERANKER_INFERENCE_ID, ".jina-reranker-v3.5")
        self.assertEqual(LLM_INFERENCE_ID, ".google-gemini-3.0-flash-chat_completion")
        self.assertEqual(LLM_INFERENCE_ID_FAST, ".google-gemini-3.0-flash-chat_completion")
