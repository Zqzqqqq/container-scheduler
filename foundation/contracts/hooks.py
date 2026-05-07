from __future__ import annotations

from typing import Protocol

from foundation.contracts.algorithm import DeploymentPlan


class PlacementHook(Protocol):
    name: str

    def plan(self, scene) -> DeploymentPlan:
        """Build the initial placement plan for an episode."""


class PostEpisodeHook(Protocol):
    def on_episode_end(self, context, metrics) -> None:
        """Observe raw runtime results after an episode ends."""


class RuntimeControlHook(Protocol):
    tick_interval_ms: int

    def on_tick(self, context) -> None:
        """Optional per-tick runtime control hook for Chapter 4 style control."""


class FaultHook(Protocol):
    def on_before_episode(self, context) -> None:
        """Optional hook reserved for Chapter 5 fault injection or recovery."""
