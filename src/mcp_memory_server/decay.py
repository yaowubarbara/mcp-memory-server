"""ACT-R and FadeMem decay computations."""

from __future__ import annotations

import math
from datetime import datetime, timezone

from .models import DecayConfig, Memory


def _parse_dt(iso: str) -> datetime:
    """Parse ISO datetime string to timezone-aware datetime."""
    dt = datetime.fromisoformat(iso)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt


def _hours_since(iso: str, now: datetime) -> float:
    """Hours elapsed since an ISO timestamp."""
    dt = _parse_dt(iso)
    delta = (now - dt).total_seconds() / 3600.0
    return max(delta, 0.001)  # avoid zero/negative


def actr_base_level(access_times: list[str], d: float, now: datetime) -> float:
    """
    ACT-R base-level activation.

    B = ln(sum(t_i^(-d))) where t_i = hours since each access.
    More accesses and more recent accesses → higher B.
    """
    if not access_times:
        return 0.0
    total = 0.0
    for ts in access_times:
        t = _hours_since(ts, now)
        total += t ** (-d)
    return math.log(max(total, 1e-10))


def fademem_decay(hours_since_last: float, beta: float, lambda_base: float) -> float:
    """
    FadeMem dual-layer decay.

    decay = exp(-lambda * dt^beta)
    STM uses beta > 1 (super-linear, fast decay).
    LTM uses beta < 1 (sub-linear, slow decay).
    """
    return math.exp(-lambda_base * (hours_since_last ** beta))


def compute_activation(memory: Memory, config: DecayConfig, now: datetime) -> float:
    """
    Combined activation score.

    Normalizes ACT-R base level to [0,1] via sigmoid, then multiplies
    by FadeMem decay. Result is in [0,1].
    """
    # ACT-R component
    b = actr_base_level(memory.access_times, config.actr_d, now)
    # Normalize to [0, 1] with sigmoid
    b_norm = 1.0 / (1.0 + math.exp(-b))

    # FadeMem component
    hours = _hours_since(memory.last_accessed, now)
    beta = config.beta_stm if memory.layer == "stm" else config.beta_ltm
    fade = fademem_decay(hours, beta, config.lambda_base)

    return b_norm * fade


def should_promote(activation: float, config: DecayConfig) -> bool:
    """Should this STM memory be promoted to LTM?"""
    return activation >= config.promote_threshold


def should_demote(activation: float, config: DecayConfig) -> bool:
    """Should this LTM memory be demoted to STM?"""
    return activation < config.demote_threshold


def should_archive(activation: float, config: DecayConfig) -> bool:
    """Should this memory be archived?"""
    return activation < config.archive_threshold
