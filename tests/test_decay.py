"""Tests for decay computations."""

from datetime import datetime, timedelta, timezone

from mcp_memory_server.decay import (
    actr_base_level,
    compute_activation,
    fademem_decay,
    should_archive,
    should_demote,
    should_promote,
)
from mcp_memory_server.models import DecayConfig, Memory


def _utc(hours_ago: float = 0) -> datetime:
    return datetime.now(timezone.utc) - timedelta(hours=hours_ago)


def _iso(hours_ago: float = 0) -> str:
    return _utc(hours_ago).isoformat()


class TestACTRBaseLevel:
    def test_single_recent_access_high(self):
        """A single very recent access should give a high base level."""
        now = _utc()
        times = [_iso(0.01)]  # accessed 36 seconds ago
        b = actr_base_level(times, d=0.5, now=now)
        assert b > 1.0

    def test_single_old_access_low(self):
        """A single old access should give a lower base level."""
        now = _utc()
        times = [_iso(100)]  # accessed 100 hours ago
        b = actr_base_level(times, d=0.5, now=now)
        assert b < 0

    def test_more_accesses_higher(self):
        """More accesses should raise the base level."""
        now = _utc()
        few = [_iso(1)]
        many = [_iso(1), _iso(2), _iso(3), _iso(4), _iso(5)]
        b_few = actr_base_level(few, d=0.5, now=now)
        b_many = actr_base_level(many, d=0.5, now=now)
        assert b_many > b_few

    def test_empty_access_list(self):
        """Empty access list returns 0."""
        assert actr_base_level([], d=0.5, now=_utc()) == 0.0


class TestFadeMemDecay:
    def test_recent_high_decay(self):
        """Very recent access should have decay close to 1."""
        d = fademem_decay(0.01, beta=1.2, lambda_base=0.1)
        assert d > 0.99

    def test_old_low_decay(self):
        """Old access should have low decay."""
        d = fademem_decay(100, beta=1.2, lambda_base=0.1)
        assert d < 0.01

    def test_stm_decays_faster_than_ltm(self):
        """STM (beta=1.2) should decay faster than LTM (beta=0.8)."""
        hours = 10
        stm = fademem_decay(hours, beta=1.2, lambda_base=0.1)
        ltm = fademem_decay(hours, beta=0.8, lambda_base=0.1)
        assert stm < ltm


class TestComputeActivation:
    def test_fresh_memory_high_activation(self):
        """A just-created memory should have high activation."""
        now = _utc()
        mem = Memory(content="test", created_at=now.isoformat(),
                     last_accessed=now.isoformat(),
                     access_times=[now.isoformat()])
        config = DecayConfig()
        a = compute_activation(mem, config, now)
        assert a > 0.7

    def test_old_untouched_memory_low(self):
        """An old, never-re-accessed memory should have low activation."""
        now = _utc()
        old = _iso(200)
        mem = Memory(content="old stuff", created_at=old,
                     last_accessed=old, access_times=[old])
        config = DecayConfig()
        a = compute_activation(mem, config, now)
        assert a < 0.3

    def test_activation_between_zero_and_one(self):
        """Activation should always be in [0, 1]."""
        now = _utc()
        for hours in [0.01, 1, 10, 100, 1000]:
            ts = _iso(hours)
            mem = Memory(content="x", created_at=ts,
                         last_accessed=ts, access_times=[ts])
            a = compute_activation(mem, DecayConfig(), now)
            assert 0 <= a <= 1.0, f"activation={a} for hours={hours}"


class TestThresholds:
    def test_promote(self):
        config = DecayConfig(promote_threshold=0.7)
        assert should_promote(0.8, config) is True
        assert should_promote(0.5, config) is False

    def test_demote(self):
        config = DecayConfig(demote_threshold=0.3)
        assert should_demote(0.2, config) is True
        assert should_demote(0.5, config) is False

    def test_archive(self):
        config = DecayConfig(archive_threshold=0.1)
        assert should_archive(0.05, config) is True
        assert should_archive(0.3, config) is False
