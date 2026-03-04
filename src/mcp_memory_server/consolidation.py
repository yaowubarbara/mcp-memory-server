"""Sleep-time memory consolidation: merge, promote, demote, archive."""

from __future__ import annotations

from datetime import datetime, timezone

from .decay import (
    compute_activation,
    should_archive,
    should_demote,
    should_promote,
)
from .models import DecayConfig, Memory


def _word_set(text: str) -> set[str]:
    """Extract a set of lowercase words from text."""
    return set(text.lower().split())


def jaccard_similarity(a: str, b: str) -> float:
    """Jaccard similarity between word sets of two texts."""
    sa, sb = _word_set(a), _word_set(b)
    if not sa or not sb:
        return 0.0
    intersection = sa & sb
    union = sa | sb
    return len(intersection) / len(union)


def find_similar_pairs(
    memories: list[Memory], threshold: float = 0.5
) -> list[tuple[Memory, Memory, float]]:
    """Find pairs of memories with Jaccard similarity above threshold."""
    pairs = []
    for i in range(len(memories)):
        for j in range(i + 1, len(memories)):
            sim = jaccard_similarity(memories[i].content, memories[j].content)
            if sim >= threshold:
                pairs.append((memories[i], memories[j], sim))
    # Sort by similarity descending
    pairs.sort(key=lambda x: x[2], reverse=True)
    return pairs


def merge_memories(a: Memory, b: Memory) -> Memory:
    """
    Merge two similar memories into one.

    Keeps the longer content, combines tags and access history.
    The merged memory inherits the higher layer.
    """
    # Keep the longer content
    primary = a if len(a.content) >= len(b.content) else b
    secondary = b if primary is a else a

    # Combine tags (deduplicated)
    merged_tags = list(set(primary.tags + secondary.tags))

    # Combine access times (sorted)
    merged_accesses = sorted(set(primary.access_times + secondary.access_times))

    # Pick higher layer
    layer_rank = {"archived": 0, "stm": 1, "ltm": 2}
    layer = primary.layer if layer_rank.get(primary.layer, 0) >= layer_rank.get(secondary.layer, 0) else secondary.layer

    # Use earliest creation and latest access
    created = min(primary.created_at, secondary.created_at)
    last_accessed = max(primary.last_accessed, secondary.last_accessed)

    return Memory(
        id=primary.id,  # keep primary's id
        content=primary.content,
        category=primary.category,
        tags=merged_tags,
        created_at=created,
        last_accessed=last_accessed,
        access_times=merged_accesses,
        layer=layer,
        strength=max(primary.strength, secondary.strength),
    )


def consolidate(
    memories: dict[str, Memory],
    config: DecayConfig,
    now: datetime | None = None,
) -> dict[str, list[str]]:
    """
    Run the full consolidation pipeline.

    Order: archive → promote → demote → merge.
    Returns a report of actions taken.
    """
    now = now or datetime.now(timezone.utc)
    report: dict[str, list[str]] = {
        "archived": [],
        "promoted": [],
        "demoted": [],
        "merged": [],
    }

    # Recompute all activations
    for mem in memories.values():
        mem.strength = compute_activation(mem, config, now)

    # 1. Archive very weak memories
    for mem in list(memories.values()):
        if mem.layer != "archived" and should_archive(mem.strength, config):
            mem.layer = "archived"
            report["archived"].append(mem.id)

    # 2. Promote strong STM → LTM
    for mem in memories.values():
        if mem.layer == "stm" and should_promote(mem.strength, config):
            mem.layer = "ltm"
            report["promoted"].append(mem.id)

    # 3. Demote weak LTM → STM
    for mem in memories.values():
        if mem.layer == "ltm" and should_demote(mem.strength, config):
            mem.layer = "stm"
            report["demoted"].append(mem.id)

    # 4. Merge similar active memories
    active = [m for m in memories.values() if m.layer != "archived"]
    pairs = find_similar_pairs(active, config.merge_similarity)
    merged_ids: set[str] = set()

    for a, b, sim in pairs:
        if a.id in merged_ids or b.id in merged_ids:
            continue
        merged = merge_memories(a, b)
        memories[merged.id] = merged
        # Remove the other one
        other_id = b.id if merged.id == a.id else a.id
        if other_id in memories:
            del memories[other_id]
        merged_ids.add(other_id)
        report["merged"].append(f"{a.id}+{b.id}→{merged.id}")

    return report
