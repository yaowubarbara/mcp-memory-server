"""JSON-backed memory store with activation-scored search."""

from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from pathlib import Path

from .decay import compute_activation
from .models import DecayConfig, Memory, MemoryStats


class MemoryStore:
    """Persistent memory store backed by a JSON file."""

    def __init__(self, filepath: str | Path | None = None, config: DecayConfig | None = None):
        self.filepath = Path(filepath or os.environ.get("MCP_MEMORY_FILE", "memory.json"))
        self.config = config or DecayConfig()
        self._memories: dict[str, Memory] = {}
        self._load()

    # --- Persistence ---

    def _load(self) -> None:
        if self.filepath.exists():
            try:
                data = json.loads(self.filepath.read_text(encoding="utf-8"))
                for d in data.get("memories", []):
                    mem = Memory.from_dict(d)
                    self._memories[mem.id] = mem
            except (json.JSONDecodeError, KeyError):
                self._memories = {}

    def _save(self) -> None:
        data = {
            "memories": [m.to_dict() for m in self._memories.values()],
            "config": self.config.to_dict(),
        }
        self.filepath.parent.mkdir(parents=True, exist_ok=True)
        self.filepath.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")

    # --- CRUD ---

    def store(self, content: str, category: str = "general", tags: list[str] | None = None) -> Memory:
        """Create and persist a new memory."""
        mem = Memory(content=content, category=category, tags=tags or [])
        self._memories[mem.id] = mem
        self._save()
        return mem

    def get(self, memory_id: str) -> Memory | None:
        return self._memories.get(memory_id)

    def delete(self, memory_id: str) -> bool:
        if memory_id in self._memories:
            del self._memories[memory_id]
            self._save()
            return True
        return False

    # --- Search ---

    def search(self, query: str, category: str | None = None, top_k: int = 5,
               now: datetime | None = None) -> list[dict]:
        """
        Search memories by keyword match, ranked by activation score.
        Accessing a memory via search counts as a "touch" (SM-2 style).
        """
        now = now or datetime.now(timezone.utc)
        query_lower = query.lower()
        query_words = set(query_lower.split())
        results = []

        for mem in self._memories.values():
            if mem.layer == "archived":
                continue
            if category and mem.category != category:
                continue

            # Keyword relevance: fraction of query words found in content
            content_lower = mem.content.lower()
            matches = sum(1 for w in query_words if w in content_lower)
            if matches == 0:
                continue
            relevance = matches / len(query_words)

            # Activation score
            activation = compute_activation(mem, self.config, now)

            # Combined score
            score = relevance * 0.4 + activation * 0.6

            results.append((mem, score, activation))

        # Sort by combined score descending
        results.sort(key=lambda x: x[1], reverse=True)
        top = results[:top_k]

        # Touch accessed memories
        for mem, _, _ in top:
            mem.touch(now)

        self._save()

        return [
            {
                "id": mem.id,
                "content": mem.content,
                "category": mem.category,
                "tags": mem.tags,
                "layer": mem.layer,
                "score": round(score, 4),
                "activation": round(activation, 4),
            }
            for mem, score, activation in top
        ]

    def list_memories(self, category: str | None = None,
                      include_archived: bool = False,
                      now: datetime | None = None) -> list[dict]:
        """List all memories with current activation scores."""
        now = now or datetime.now(timezone.utc)
        results = []
        for mem in self._memories.values():
            if not include_archived and mem.layer == "archived":
                continue
            if category and mem.category != category:
                continue
            activation = compute_activation(mem, self.config, now)
            mem.strength = activation
            results.append({
                "id": mem.id,
                "content": mem.content[:100] + ("..." if len(mem.content) > 100 else ""),
                "category": mem.category,
                "tags": mem.tags,
                "layer": mem.layer,
                "strength": round(activation, 4),
                "access_count": len(mem.access_times),
                "created_at": mem.created_at,
            })
        results.sort(key=lambda x: x["strength"], reverse=True)
        self._save()
        return results

    def get_stats(self, now: datetime | None = None) -> MemoryStats:
        """Compute aggregate statistics."""
        now = now or datetime.now(timezone.utc)
        stats = MemoryStats()
        total_strength = 0.0
        for mem in self._memories.values():
            activation = compute_activation(mem, self.config, now)
            mem.strength = activation
            stats.total += 1
            total_strength += activation
            if mem.layer == "stm":
                stats.stm_count += 1
            elif mem.layer == "ltm":
                stats.ltm_count += 1
            elif mem.layer == "archived":
                stats.archived_count += 1
            stats.categories[mem.category] = stats.categories.get(mem.category, 0) + 1
        if stats.total > 0:
            stats.avg_strength = total_strength / stats.total
        return stats

    @property
    def memories(self) -> dict[str, Memory]:
        """Direct access to the memories dict (for consolidation)."""
        return self._memories

    def save(self) -> None:
        """Public save (for consolidation to call after modifications)."""
        self._save()
