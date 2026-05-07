from __future__ import annotations

from foundation.contracts import DeploymentPlan


class RoundRobinPlacementHook:
    name = "round_robin"

    def plan(self, scene) -> DeploymentPlan:
        placements = {
            service.service_id: (scene.edge_nodes[index % len(scene.edge_nodes)].node_id,)
            for index, service in enumerate(scene.services)
        }
        return DeploymentPlan(placements=placements, metadata={"strategy": self.name})
