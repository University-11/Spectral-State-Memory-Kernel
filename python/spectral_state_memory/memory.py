"""External-memory write policy based on information gain."""

from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass(frozen=True)
class MemoryWriteDecision:
    """Diagnostic result for an information-gain memory write decision."""

    should_write: bool
    information_gain: float
    threshold: float
    base_nll: float
    base_mem_nll: float


def information_gain(base_nll: float, base_mem_nll: float) -> float:
    """Return ``Delta I_t = base_nll - base_mem_nll`` for one token/patch."""

    _validate_nll("base_nll", base_nll)
    _validate_nll("base_mem_nll", base_mem_nll)
    return base_nll - base_mem_nll


def should_write_to_memory(base_nll: float, base_mem_nll: float, tau: float = 0.0) -> bool:
    """Return True when the memory-augmented model reduces NLL by more than ``tau``.

    The rule follows the document's write policy:

    ``Delta I_t = l_t^base - l_t^(base+mem)``, write if ``Delta I_t > tau``.
    """

    return memory_write_decision(base_nll, base_mem_nll, tau).should_write


def memory_write_decision(
    base_nll: float,
    base_mem_nll: float,
    tau: float = 0.0,
) -> MemoryWriteDecision:
    """Return a write decision plus the measured information gain."""

    _validate_threshold(tau)
    gain = information_gain(base_nll, base_mem_nll)
    return MemoryWriteDecision(
        should_write=gain > tau,
        information_gain=gain,
        threshold=tau,
        base_nll=base_nll,
        base_mem_nll=base_mem_nll,
    )


def _validate_nll(name: str, value: float) -> None:
    if not math.isfinite(value):
        raise ValueError(f"{name} must be finite")


def _validate_threshold(tau: float) -> None:
    if not math.isfinite(tau):
        raise ValueError("tau must be finite")
    if tau < 0.0:
        raise ValueError("tau must be non-negative")

