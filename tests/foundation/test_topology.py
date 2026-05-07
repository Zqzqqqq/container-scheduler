from foundation.network import NetworkTopology


def test_weighted_topology_exposes_link_metrics_and_weighted_shortest_delay():
    topology = NetworkTopology(
        adjacency={0: (1, 2), 1: (0, 2), 2: (0, 1)},
        edge_metrics={
            (0, 1): {"wired_delay_ms": 4.0, "bandwidth_mbps": 100.0},
            (1, 2): {"wired_delay_ms": 3.0, "bandwidth_mbps": 100.0},
            (0, 2): {"wired_delay_ms": 20.0, "bandwidth_mbps": 10.0},
        },
    )

    assert topology.link_delay_ms(0, 1) == 4.0
    assert topology.link_bandwidth_mbps(1, 2) == 100.0
    assert topology.shortest_path_delay_ms(0, 2) == 7.0
