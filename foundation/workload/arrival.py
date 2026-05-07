from __future__ import annotations

import math
from dataclasses import dataclass, field

from foundation.config import (
    BURSTY_BURST_DURATION,
    BURSTY_BURST_INTERVAL_FACTOR,
    BURSTY_BURST_PROBABILITY,
    MIXED_ARRIVAL_WEIGHTS,
    TIME_VARYING_PEAK_FACTOR,
    TIME_VARYING_PERIOD_MS,
    TIME_VARYING_VALLEY_FACTOR,
)
from foundation.utils.seeding import build_rng


@dataclass(slots=True)
class DeterministicArrivalGenerator:
    start_ms: int
    interval_ms: int
    started: bool = False

    def next_interval_ms(self) -> int:
        if not self.started:
            self.started = True
            return int(self.start_ms)
        return int(self.interval_ms)


@dataclass(slots=True)
class PoissonArrivalGenerator:
    start_ms: int
    interval_ms: int
    seed: int
    started: bool = False
    _rng: object = field(init=False, repr=False)

    def __post_init__(self) -> None:
        self._rng = build_rng(self.seed)

    def next_interval_ms(self) -> int:
        if not self.started:
            self.started = True
            return int(self.start_ms)
        mean = max(float(self.interval_ms), 1.0)
        return max(1, int(self._rng.expovariate(1.0 / mean)))


@dataclass(slots=True)
class BurstyArrivalGenerator:
    start_ms: int
    interval_ms: int
    seed: int
    started: bool = False
    in_burst: bool = False
    burst_remaining: int = 0
    _rng: object = field(init=False, repr=False)

    def __post_init__(self) -> None:
        self._rng = build_rng(self.seed)

    def next_interval_ms(self) -> int:
        if not self.started:
            self.started = True
            return int(self.start_ms)
        base = max(float(self.interval_ms), 1.0)
        burst_interval = max(1.0, base * BURSTY_BURST_INTERVAL_FACTOR)
        if self.in_burst:
            self.burst_remaining -= 1
            if self.burst_remaining <= 0:
                self.in_burst = False
            return max(1, int(self._rng.expovariate(1.0 / burst_interval)))
        if self._rng.random() < BURSTY_BURST_PROBABILITY:
            self.in_burst = True
            self.burst_remaining = BURSTY_BURST_DURATION
            return max(1, int(self._rng.expovariate(1.0 / burst_interval)))
        return max(1, int(self._rng.expovariate(1.0 / base)))


@dataclass(slots=True)
class TimeVaryingArrivalGenerator:
    start_ms: int
    interval_ms: int
    seed: int
    started: bool = False
    current_time_ms: int = 0
    _rng: object = field(init=False, repr=False)

    def __post_init__(self) -> None:
        self._rng = build_rng(self.seed)

    def next_interval_ms(self) -> int:
        if not self.started:
            self.started = True
            return int(self.start_ms)
        phase = (self.current_time_ms % TIME_VARYING_PERIOD_MS) / TIME_VARYING_PERIOD_MS
        factor = TIME_VARYING_PEAK_FACTOR + ((math.sin(phase * 2.0 * math.pi) + 1.0) / 2.0) * (
            TIME_VARYING_VALLEY_FACTOR - TIME_VARYING_PEAK_FACTOR
        )
        interval = max(1, int(self._rng.expovariate(1.0 / max(self.interval_ms * factor, 1.0))))
        self.current_time_ms += interval
        return interval


@dataclass(slots=True)
class MixedArrivalGenerator:
    start_ms: int
    interval_ms: int
    seed: int
    started: bool = False
    in_burst: bool = False
    burst_remaining: int = 0
    current_time_ms: int = 0
    _rng: object = field(init=False, repr=False)

    def __post_init__(self) -> None:
        self._rng = build_rng(self.seed)

    def next_interval_ms(self) -> int:
        if not self.started:
            self.started = True
            return int(self.start_ms)
        pattern = self._pick_pattern()
        interval = self._next_for_pattern(pattern)
        self.current_time_ms += interval
        return interval

    def _pick_pattern(self) -> str:
        value = self._rng.random()
        cumulative = 0.0
        for pattern, weight in MIXED_ARRIVAL_WEIGHTS:
            cumulative += weight
            if value <= cumulative:
                return pattern
        return MIXED_ARRIVAL_WEIGHTS[-1][0]

    def _next_for_pattern(self, pattern: str) -> int:
        base = max(float(self.interval_ms), 1.0)
        if pattern == "deterministic":
            return int(base)
        if pattern == "poisson":
            return max(1, int(self._rng.expovariate(1.0 / base)))
        if pattern == "bursty":
            burst_interval = max(1.0, base * BURSTY_BURST_INTERVAL_FACTOR)
            if self.in_burst:
                self.burst_remaining -= 1
                if self.burst_remaining <= 0:
                    self.in_burst = False
                return max(1, int(self._rng.expovariate(1.0 / burst_interval)))
            if self._rng.random() < BURSTY_BURST_PROBABILITY:
                self.in_burst = True
                self.burst_remaining = BURSTY_BURST_DURATION
                return max(1, int(self._rng.expovariate(1.0 / burst_interval)))
            return max(1, int(self._rng.expovariate(1.0 / base)))
        phase = (self.current_time_ms % TIME_VARYING_PERIOD_MS) / TIME_VARYING_PERIOD_MS
        factor = TIME_VARYING_PEAK_FACTOR + ((math.sin(phase * 2.0 * math.pi) + 1.0) / 2.0) * (
            TIME_VARYING_VALLEY_FACTOR - TIME_VARYING_PEAK_FACTOR
        )
        return max(1, int(self._rng.expovariate(1.0 / max(base * factor, 1.0))))


def build_arrival_generator(*, pattern: str, start_ms: int, base_interval_ms: int, seed: int):
    if pattern == "deterministic":
        return DeterministicArrivalGenerator(start_ms=start_ms, interval_ms=base_interval_ms)
    if pattern == "poisson":
        return PoissonArrivalGenerator(start_ms=start_ms, interval_ms=base_interval_ms, seed=seed)
    if pattern == "bursty":
        return BurstyArrivalGenerator(start_ms=start_ms, interval_ms=base_interval_ms, seed=seed)
    if pattern == "time_varying":
        return TimeVaryingArrivalGenerator(start_ms=start_ms, interval_ms=base_interval_ms, seed=seed)
    if pattern == "mixed":
        return MixedArrivalGenerator(start_ms=start_ms, interval_ms=base_interval_ms, seed=seed)
    raise ValueError(f"Unsupported arrival pattern: {pattern}")
