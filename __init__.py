"""Atlas Hermes plugin entry. Names MemoryProvider for discovery and exposes register(ctx)."""

from agent.memory_provider import MemoryProvider

from .provider import AtlasHermesMemoryProvider


def register(ctx):
    ctx.register_memory_provider(AtlasHermesMemoryProvider())


__all__ = ["MemoryProvider", "AtlasHermesMemoryProvider", "register"]
