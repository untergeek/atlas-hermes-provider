"""Atlas Hermes MemoryProvider. Config is env-var only; save_config stays the base no-op."""

from __future__ import annotations

import json
import os
from typing import Any

from agent.memory_provider import MemoryProvider


def _ops():
    if __package__:
        from .atlas.consolidate import consolidate
        from .atlas.memory.operations import recall_memory, write_memory
        from .atlas.tools import dispatch, tool_schemas
    else:
        from atlas.consolidate import consolidate
        from atlas.memory.operations import recall_memory, write_memory
        from atlas.tools import dispatch, tool_schemas
    return recall_memory, write_memory, dispatch, tool_schemas, consolidate


def _user_id_from(kwargs: dict[str, Any]) -> str:
    supplied = kwargs.get("user_id")
    if supplied:
        return supplied
    from_env = os.environ.get("USER_ID_DEFAULT")
    if from_env:
        return from_env
    return "default"


class AtlasHermesMemoryProvider(MemoryProvider):
    def __init__(self) -> None:
        self._es = None
        self._user_id = "default"
        self._session_id = ""

    @property
    def name(self) -> str:
        return "atlas_hermes"

    def is_available(self) -> bool:
        return bool(os.environ.get("ELASTICSEARCH_URL") and os.environ.get("ELASTIC_API_KEY"))

    def initialize(self, session_id: str, **kwargs) -> None:
        from elasticsearch import Elasticsearch

        self._session_id = session_id
        self._user_id = _user_id_from(kwargs)
        self._es = Elasticsearch(
            hosts=[os.environ["ELASTICSEARCH_URL"]],
            api_key=os.environ["ELASTIC_API_KEY"],
        )

    def prefetch(self, query: str, *, session_id: str = "") -> str:
        recall_memory, *_rest = _ops()
        hits = recall_memory(
            self._es,
            query=query,
            user_id=self._user_id,
            include_catalog=False,
        )
        lines = []
        for hit in hits:
            src = hit.get("source") or {}
            text = src.get("text") or src.get("trigger_text") or ""
            if text:
                lines.append(text)
        return "\n".join(lines)

    def sync_turn(
        self,
        user_content: str,
        assistant_content: str,
        *,
        session_id: str = "",
        messages=None,
        turn_author=None,
    ) -> None:
        from agent.memory_provider import spawn_context_thread

        thread = spawn_context_thread(
            self._persist_user_turn,
            name="atlas_hermes_sync",
            kwargs={
                "user_content": user_content,
                "session_id": session_id or self._session_id,
            },
        )
        thread.start()

    def _persist_user_turn(self, *, user_content: str, session_id: str) -> None:
        _recall, write_memory, _dispatch, _schemas, consolidate = _ops()
        write_memory(
            self._es,
            user_id=self._user_id,
            memory_type="episodic",
            text=user_content,
            session_id=session_id or None,
            role="user",
        )
        consolidate(self._es, user_id=self._user_id)

    def get_tool_schemas(self) -> list[dict[str, Any]]:
        _recall, _write, _dispatch, tool_schemas, _consolidate = _ops()
        return tool_schemas()

    def handle_tool_call(self, tool_name: str, args: dict[str, Any], **kwargs) -> str:
        _recall, _write, dispatch, _schemas, _consolidate = _ops()
        return json.dumps(
            dispatch(self._es, user_id=self._user_id, name=tool_name, arguments=args)
        )

    def get_config_schema(self) -> list[dict[str, Any]]:
        return [
            {"key": "elasticsearch_url", "env_var": "ELASTICSEARCH_URL", "secret": False},
            {"key": "elasticsearch_api_key", "env_var": "ELASTIC_API_KEY", "secret": True},
            {
                "key": "user_id_default",
                "env_var": "USER_ID_DEFAULT",
                "default": "default",
                "secret": False,
            },
        ]
