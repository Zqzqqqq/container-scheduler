from __future__ import annotations

from typing import Protocol


class RoutingPolicy(Protocol):
    def select_handle(self, context, service_id: str, origin_node_id: int):
        """Pick a container handle for a service request."""


class NearestHopRoutingPolicy:
    name = "nearest_hop"

    def select_handle(self, context, service_id: str, origin_node_id: int):
        handles = context.placement_resources.get(service_id, [])
        if not handles:
            return None
        return min(
            handles,
            key=lambda handle: (
                context.runtime.shortest_path_delay_ms(origin_node_id, handle.instance.node_id),
                handle.instance.node_id,
                handle.instance.instance_id,
            ),
        )


class LoadAwareRoutingPolicy:
    name = "load_aware"

    def select_handle(self, context, service_id: str, origin_node_id: int):
        handles = context.placement_resources.get(service_id, [])
        if not handles:
            return None
        return min(
            handles,
            key=lambda handle: (
                handle.instance.active_requests,
                context.runtime.shortest_path_delay_ms(origin_node_id, handle.instance.node_id),
                handle.instance.node_id,
            ),
        )
