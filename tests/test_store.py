"""Tests for memory store."""

import json
import tempfile
from pathlib import Path

from mcp_memory_server.memory_store import MemoryStore
from mcp_memory_server.models import DecayConfig


def _make_store(tmp_path: Path | None = None) -> MemoryStore:
    if tmp_path is None:
        tmp_path = Path(tempfile.mkdtemp())
    fp = tmp_path / "test_memory.json"
    return MemoryStore(filepath=fp)


class TestStoreCRUD:
    def test_store_and_get(self, tmp_path):
        store = _make_store(tmp_path)
        mem = store.store("Python is great", category="tech", tags=["python"])
        assert mem.content == "Python is great"
        assert mem.category == "tech"
        assert "python" in mem.tags
        fetched = store.get(mem.id)
        assert fetched is not None
        assert fetched.content == mem.content

    def test_delete(self, tmp_path):
        store = _make_store(tmp_path)
        mem = store.store("to delete")
        assert store.delete(mem.id) is True
        assert store.get(mem.id) is None
        assert store.delete("nonexistent") is False

    def test_persistence(self, tmp_path):
        fp = tmp_path / "persist.json"
        store1 = MemoryStore(filepath=fp)
        store1.store("persistent memory", category="test")

        # Reload from same file
        store2 = MemoryStore(filepath=fp)
        memories = store2.list_memories()
        assert len(memories) == 1
        assert memories[0]["content"] == "persistent memory"

    def test_json_file_structure(self, tmp_path):
        fp = tmp_path / "structure.json"
        store = MemoryStore(filepath=fp)
        store.store("hello world")
        data = json.loads(fp.read_text())
        assert "memories" in data
        assert "config" in data
        assert len(data["memories"]) == 1


class TestSearch:
    def test_basic_search(self, tmp_path):
        store = _make_store(tmp_path)
        store.store("Python programming language", tags=["python"])
        store.store("JavaScript framework React", tags=["js"])
        store.store("Python data science with pandas", tags=["python"])

        results = store.search("Python")
        assert len(results) >= 2
        # Python memories should rank higher
        contents = [r["content"] for r in results]
        assert any("Python" in c for c in contents)

    def test_search_with_category_filter(self, tmp_path):
        store = _make_store(tmp_path)
        store.store("Python tip", category="tech")
        store.store("Python recipe", category="cooking")

        results = store.search("Python", category="tech")
        assert len(results) == 1
        assert results[0]["category"] == "tech"

    def test_search_touches_memories(self, tmp_path):
        store = _make_store(tmp_path)
        mem = store.store("searchable content")
        initial_accesses = len(mem.access_times)

        store.search("searchable")
        assert len(mem.access_times) == initial_accesses + 1

    def test_search_no_results(self, tmp_path):
        store = _make_store(tmp_path)
        store.store("hello world")
        results = store.search("nonexistent query xyz")
        assert results == []


class TestListAndStats:
    def test_list_excludes_archived(self, tmp_path):
        store = _make_store(tmp_path)
        m1 = store.store("active memory")
        m2 = store.store("archived memory")
        m2.layer = "archived"
        store.save()

        visible = store.list_memories()
        assert len(visible) == 1
        assert visible[0]["id"] == m1.id

        all_mems = store.list_memories(include_archived=True)
        assert len(all_mems) == 2

    def test_stats(self, tmp_path):
        store = _make_store(tmp_path)
        store.store("mem1", category="tech")
        store.store("mem2", category="tech")
        store.store("mem3", category="personal")

        stats = store.get_stats()
        assert stats.total == 3
        assert stats.stm_count == 3
        assert stats.categories["tech"] == 2
        assert stats.categories["personal"] == 1
        assert stats.avg_strength > 0
