"""FastMCP server exposing cognitive memory tools."""

from __future__ import annotations

import os
from datetime import datetime, timedelta, timezone

from fastmcp import FastMCP

from .consolidation import consolidate
from .memory_store import MemoryStore
from .models import DecayConfig

mcp = FastMCP("memory-server")

# Global store, initialized lazily
_store: MemoryStore | None = None


def _get_store() -> MemoryStore:
    global _store
    if _store is None:
        filepath = os.environ.get("MCP_MEMORY_FILE", "memory.json")
        _store = MemoryStore(filepath=filepath)
    return _store


@mcp.tool()
def store_memory(content: str, category: str = "general", tags: list[str] | None = None) -> dict:
    """Store a new memory in the short-term layer.

    Args:
        content: The memory content to store.
        category: Category for organization (e.g. "tech", "personal", "work").
        tags: Optional list of tags for filtering.

    Returns:
        The stored memory with its ID and metadata.
    """
    store = _get_store()
    mem = store.store(content, category, tags or [])
    return {
        "status": "stored",
        "id": mem.id,
        "content": mem.content,
        "category": mem.category,
        "layer": mem.layer,
        "strength": round(mem.strength, 4),
    }


@mcp.tool()
def search_memory(query: str, category: str | None = None, top_k: int = 5) -> dict:
    """Search memories ranked by activation score.

    Finds memories matching the query keywords, ranked by a combination of
    keyword relevance (40%) and cognitive activation score (60%). Accessing
    a memory via search reinforces it (SM-2 style spaced repetition).

    Args:
        query: Search query (keyword matching).
        category: Optional category filter.
        top_k: Maximum number of results to return.

    Returns:
        List of matching memories with scores.
    """
    store = _get_store()
    results = store.search(query, category=category, top_k=top_k)
    return {"results": results, "count": len(results)}


@mcp.tool()
def list_memories(category: str | None = None, include_archived: bool = False) -> dict:
    """List all memories with current activation scores.

    Args:
        category: Optional category filter.
        include_archived: Whether to include archived (very low activation) memories.

    Returns:
        List of all memories sorted by activation strength.
    """
    store = _get_store()
    memories = store.list_memories(category=category, include_archived=include_archived)
    return {"memories": memories, "count": len(memories)}


@mcp.tool()
def delete_memory(memory_id: str) -> dict:
    """Hard delete a memory by ID.

    Args:
        memory_id: The ID of the memory to delete.

    Returns:
        Status of the deletion.
    """
    store = _get_store()
    success = store.delete(memory_id)
    if success:
        return {"status": "deleted", "id": memory_id}
    return {"status": "not_found", "id": memory_id}


@mcp.tool()
def get_memory_stats() -> dict:
    """Get a dashboard of memory statistics.

    Returns counts by layer (STM/LTM/archived), average activation
    strength, and category distribution.

    Returns:
        Memory statistics dashboard.
    """
    store = _get_store()
    stats = store.get_stats()
    return stats.to_dict()


@mcp.tool()
def consolidate_now() -> dict:
    """Run memory consolidation: archive, promote, demote, and merge.

    This is the "sleep cycle" for the memory system. It:
    1. Archives memories with very low activation (< 0.1)
    2. Promotes strong short-term memories to long-term (>= 0.7)
    3. Demotes weak long-term memories back to short-term (< 0.3)
    4. Merges similar memories (Jaccard similarity >= 0.5)

    Returns:
        Report of all consolidation actions taken.
    """
    store = _get_store()
    report = consolidate(store.memories, store.config)
    store.save()
    return {"status": "consolidated", "report": report}


@mcp.tool()
def _debug_time_travel(hours: float) -> dict:
    """[Debug] Artificially age all memories by shifting their timestamps back.

    Useful for demo recordings to show decay behavior without waiting.

    Args:
        hours: Number of hours to shift all timestamps back.

    Returns:
        Number of memories affected.
    """
    store = _get_store()
    delta = timedelta(hours=hours)
    count = 0
    for mem in store.memories.values():
        created = datetime.fromisoformat(mem.created_at)
        mem.created_at = (created - delta).isoformat()
        last = datetime.fromisoformat(mem.last_accessed)
        mem.last_accessed = (last - delta).isoformat()
        mem.access_times = [
            (datetime.fromisoformat(t) - delta).isoformat()
            for t in mem.access_times
        ]
        count += 1
    store.save()
    return {"status": "time_traveled", "hours": hours, "memories_affected": count}


def main():
    mcp.run()


if __name__ == "__main__":
    main()
