from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Mapping, Protocol

if TYPE_CHECKING:
    from foundation.scenes.builder import BuiltScene


@dataclass(frozen=True, slots=True)
class DeploymentPlan:
    placements: Mapping[str, tuple[int, ...]]
    prewarm_layers: Mapping[int, tuple[str, ...]] = field(default_factory=dict)
    metadata: Mapping[str, float | int | str] = field(default_factory=dict)

    def instance_count(self) -> int:
        return sum(len(node_ids) for node_ids in self.placements.values())


class AlgorithmContract(Protocol):
    name: str

    def plan(self, scene: "BuiltScene") -> DeploymentPlan:
        """Create a deployment plan for a built scene."""


class PlacementHook(AlgorithmContract, Protocol):
    """Placement hook executed before an episode starts."""
