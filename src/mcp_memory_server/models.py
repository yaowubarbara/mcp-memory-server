"""Data models for the memory system."""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any


def _now() -> datetime:
    return datetime.now(timezone.utc)


def _now_iso() -> str:
    return _now().isoformat()


@dataclass
class DecayConfig:
    """Tunable parameters for memory decay."""

    # ACT-R decay parameter
    actr_d: float = 0.5

    # FadeMem parameters
    lambda_base: float = 0.1
    beta_stm: float = 1.2   # fast, super-linear decay for short-term
    beta_ltm: float = 0.8   # slow, sub-linear decay for long-term

    # Layer transition thresholds
    promote_threshold: float = 0.7   # STM → LTM
    demote_threshold: float = 0.3    # LTM → STM
    archive_threshold: float = 0.1   # → archived

    # Consolidation similarity threshold (Jaccard)
    merge_similarity: float = 0.5

    def to_dict(self) -> dict[str, Any]:
        return {
            "actr_d": self.actr_d,
            "lambda_base": self.lambda_base,
            "beta_stm": self.beta_stm,
            "beta_ltm": self.beta_ltm,
            "promote_threshold": self.promote_threshold,
            "demote_threshold": self.demote_threshold,
            "archive_threshold": self.archive_threshold,
            "merge_similarity": self.merge_similarity,
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> DecayConfig:
        return cls(**{k: v for k, v in d.items() if k in cls.__dataclass_fields__})


@dataclass
class Memory:
    """A single memory unit with metadata for decay computation."""

    id: str = field(default_factory=lambda: uuid.uuid4().hex[:12])
    content: str = ""
    category: str = "general"
    tags: list[str] = field(default_factory=list)

    # Timestamps
    created_at: str = field(default_factory=_now_iso)
    last_accessed: str = field(default_factory=_now_iso)

    # Access history — list of ISO timestamps when this memory was accessed
    access_times: list[str] = field(default_factory=list)

    # Layer: "stm" (short-term), "ltm" (long-term), "archived"
    layer: str = "stm"

    # Current activation strength (cached, recomputed on access)
    strength: float = 1.0

    def __post_init__(self) -> None:
        if not self.access_times:
            self.access_times = [self.created_at]

    def touch(self, now: datetime | None = None) -> None:
        """Record an access event."""
        ts = (now or _now()).isoformat()
        self.access_times.append(ts)
        self.last_accessed = ts

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "content": self.content,
            "category": self.category,
            "tags": self.tags,
            "created_at": self.created_at,
            "last_accessed": self.last_accessed,
            "access_times": self.access_times,
            "layer": self.layer,
            "strength": self.strength,
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> Memory:
        mem = cls(
            id=d["id"],
            content=d["content"],
            category=d.get("category", "general"),
            tags=d.get("tags", []),
            created_at=d["created_at"],
            last_accessed=d["last_accessed"],
            access_times=d.get("access_times", [d["created_at"]]),
            layer=d.get("layer", "stm"),
            strength=d.get("strength", 1.0),
        )
        return mem


@dataclass
class MemoryStats:
    """Aggregated statistics for the memory store."""

    total: int = 0
    stm_count: int = 0
    ltm_count: int = 0
    archived_count: int = 0
    avg_strength: float = 0.0
    categories: dict[str, int] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "total": self.total,
            "stm_count": self.stm_count,
            "ltm_count": self.ltm_count,
            "archived_count": self.archived_count,
            "avg_strength": round(self.avg_strength, 4),
            "categories": self.categories,
        }
