"""Shared document reads for atlas_docs (OpenViking replacement).

Owner decision (2026-11-24, principal pick "1"):
atlas_docs is a SHARED artifact store. `user_id` on each doc is
PROVENANCE ONLY (which agent migrated/wrote it). Reads MUST NOT
filter on user_id — an orchestrator-authored slice doc must be
readable by engineer{1,2,3}, reviewer, researcher, etc.

Tool shape:
- get_atlas_doc(es, document_id) -> dict | None  (ES GET, no filter)
- search_atlas_docs(es, query, k=10) -> list[dict]  (BM25+semantic, no filter)

Cross-user test: write with user_id=orchestrator, read with user_id=engineer1
-> must hit. That test guards this module.
"""

from __future__ import annotations

import logging
from typing import Any

from elasticsearch import Elasticsearch, NotFoundError

logger = logging.getLogger(__name__)

INDEX_DOCS = "atlas_docs"


def get_atlas_doc(es: Elasticsearch, document_id: str) -> dict[str, Any] | None:
    """GET a doc by document_id. No user_id filter by design."""
    if not document_id:
        return None
    try:
        resp = es.get(index=INDEX_DOCS, id=document_id)
    except NotFoundError:
        return None
    # elasticsearch-py 9 returns ObjectApiResponse (dict-like, but not dict).
    # Read _source via attribute, fall back to dict access.
    src = None
    try:
        src = resp._source  # type: ignore[attr-defined]
    except Exception:
        src = None
    if not isinstance(src, dict):
        try:
            src = resp.get("_source", {})  # type: ignore[attr-defined]
        except Exception:
            src = {}
    return src or None


def search_atlas_docs(
    es: Elasticsearch, query: str, *, k: int = 10
) -> list[dict[str, Any]]:
    """Search docs. No user_id filter by design — shared store."""
    if not query or not query.strip():
        return []
    k = max(1, min(int(k), 20))
    try:
        resp = es.search(
            index=INDEX_DOCS,
            size=k,
            query={
                "bool": {
                    "should": [
                        {"match": {"text": {"query": query, "operator": "or"}}},
                        {"semantic": {"query": query, "field": "semantic_content"}},
                    ],
                    "minimum_should_match": 1,
                }
            },
        )
    except Exception as exc:  # keep parity robust vs reranker timeouts
        logger.warning("atlas_docs search failed: %s", exc)
        return []
    hits: list[dict[str, Any]] = []
    for h in resp.get("hits", {}).get("hits", []):
        src = h.get("_source", {}) or {}
        hits.append(
            {
                "id": h.get("_id"),
                "document_id": src.get("document_id"),
                "text": src.get("text", ""),
                "user_id": src.get("user_id"),  # provenance, not a filter
                "score": h.get("_score"),
            }
        )
    return hits
