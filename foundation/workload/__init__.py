"""Shared workload primitives used by the foundation layer."""

from foundation.workload.arrival import (
    BurstyArrivalGenerator,
    DeterministicArrivalGenerator,
    MixedArrivalGenerator,
    PoissonArrivalGenerator,
    TimeVaryingArrivalGenerator,
    build_arrival_generator,
)

__all__ = [
    "BurstyArrivalGenerator",
    "DeterministicArrivalGenerator",
    "MixedArrivalGenerator",
    "PoissonArrivalGenerator",
    "TimeVaryingArrivalGenerator",
    "build_arrival_generator",
]
