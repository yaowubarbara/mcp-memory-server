"""Tests for consolidation logic."""

from datetime import datetime, timedelta, timezone

from mcp_memory_server.consolidation import (
    consolidate,
    find_similar_pairs,
    jaccard_similarity,
    merge_memories,
)
from mcp_memory_server.models import DecayConfig, Memory


def _utc(hours_ago: float = 0) -> datetime:
    return datetime.now(timezone.utc) - timedelta(hours=hours_ago)


def _iso(hours_ago: float = 0) -> str:
    return _utc(hours_ago).isoformat()


class TestJaccardSimilarity:
    def test_identical(self):
        assert jaccard_similarity("hello world", "hello world") == 1.0

    def test_completely_different(self):
        assert jaccard_similarity("hello world", "foo bar") == 0.0

    def test_partial_overlap(self):
        sim = jaccard_similarity("python programming language", "python scripting language")
        # "python" and "language" overlap; "programming" vs "scripting" differ
        # intersection=2, union=4 → 0.5
        assert 0.4 <= sim <= 0.6

    def test_empty_string(self):
        assert jaccard_similarity("", "hello") == 0.0


class TestFindSimilarPairs:
    def test_finds_similar(self):
        m1 = Memory(id="a", content="python programming language")
        m2 = Memory(id="b", content="python scripting language")
        m3 = Memory(id="c", content="cooking Italian pasta recipe")
        pairs = find_similar_pairs([m1, m2, m3], threshold=0.4)
        assert len(pairs) == 1
        ids = {pairs[0][0].id, pairs[0][1].id}
        assert ids == {"a", "b"}

    def test_no_similar(self):
        m1 = Memory(id="a", content="hello world")
        m2 = Memory(id="b", content="foo bar baz")
        pairs = find_similar_pairs([m1, m2], threshold=0.5)
        assert pairs == []


class TestMergeMemories:
    def test_keeps_longer_content(self):
        m1 = Memory(id="a", content="short")
        m2 = Memory(id="b", content="this is much longer content")
        merged = merge_memories(m1, m2)
        assert merged.content == "this is much longer content"

    def test_combines_tags(self):
        m1 = Memory(id="a", content="test", tags=["python", "ai"])
        m2 = Memory(id="b", content="test content longer", tags=["ai", "ml"])
        merged = merge_memories(m1, m2)
        assert set(merged.tags) == {"python", "ai", "ml"}

    def test_combines_access_history(self):
        t1 = _iso(10)
        t2 = _iso(5)
        t3 = _iso(1)
        m1 = Memory(id="a", content="test", access_times=[t1, t3])
        m2 = Memory(id="b", content="test longer", access_times=[t2])
        merged = merge_memories(m1, m2)
        assert len(merged.access_times) == 3


class TestConsolidate:
    def test_archives_weak_memories(self):
        now = _utc()
        old = _iso(500)
        mem = Memory(id="old1", content="ancient memory", created_at=old,
                     last_accessed=old, access_times=[old], layer="stm")
        memories = {mem.id: mem}
        config = DecayConfig()
        report = consolidate(memories, config, now)
        assert "old1" in report["archived"]
        assert memories["old1"].layer == "archived"

    def test_promotes_strong_stm(self):
        now = _utc()
        ts = now.isoformat()
        # Create a memory with many very recent accesses
        accesses = [(_utc(i * 0.01)).isoformat() for i in range(20)]
        mem = Memory(id="hot1", content="frequently accessed",
                     created_at=accesses[0], last_accessed=ts,
                     access_times=accesses, layer="stm")
        memories = {mem.id: mem}
        config = DecayConfig()
        report = consolidate(memories, config, now)
        assert "hot1" in report["promoted"]
        assert memories["hot1"].layer == "ltm"

    def test_merges_similar(self):
        now = _utc()
        ts = now.isoformat()
        m1 = Memory(id="s1", content="python programming language guide",
                     created_at=ts, last_accessed=ts, access_times=[ts])
        m2 = Memory(id="s2", content="python programming language tutorial",
                     created_at=ts, last_accessed=ts, access_times=[ts])
        memories = {"s1": m1, "s2": m2}
        config = DecayConfig(merge_similarity=0.5)
        report = consolidate(memories, config, now)
        assert len(report["merged"]) == 1
        assert len(memories) == 1
