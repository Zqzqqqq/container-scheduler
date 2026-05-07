from pathlib import Path

from foundation.contracts.scenes import SceneSpec
from foundation.environment import RuntimeEnvironment
from foundation.entities import ContainerInstance, EdgeNodeDefinition, ImageLayer, RuntimeEdgeNode, RuntimeUser
from foundation.scenes import SceneBuilder
from foundation.entities.models import Coordinate


def test_runtime_environment_reset_preserves_static_scene_and_clears_dynamic_state():
    repo_root = Path(__file__).resolve().parents[2]
    scene = SceneBuilder(repo_root / "data").build(
        SceneSpec(dataset_root=repo_root / "data", num_edge_servers=6, num_users=10, num_services=3, seed=5)
    )
    runtime = RuntimeEnvironment(
        scene=scene,
        edge_nodes=[RuntimeEdgeNode(definition=node) for node in scene.edge_nodes],
        users=[RuntimeUser(definition=user) for user in scene.users],
    )
    runtime.containers.append(ContainerInstance(instance_id=1, service_id=scene.services[0].service_id, node_id=0))
    runtime.jobs.append(object())
    runtime.tasks.append(object())
    runtime.requests.append(object())
    runtime.edge_nodes[0].cached_layers.add("L_TEST")
    fingerprint = runtime.scene.fingerprint()

    runtime.reset_dynamic_state()

    assert runtime.scene.fingerprint() == fingerprint
    assert runtime.containers == []
    assert runtime.jobs == []
    assert runtime.tasks == []
    assert runtime.requests == []
    assert runtime.edge_nodes[0].cached_layers == set()


def test_runtime_edge_node_evicts_oldest_cached_layer_when_capacity_exceeded():
    node = RuntimeEdgeNode(
        definition=EdgeNodeDefinition(
            node_id=0,
            coordinate=Coordinate(x=0, y=0),
            coverage=100,
            max_containers=2,
            frequency_hz=1_000_000_000,
        ),
        cache_capacity_bytes=100,
    )

    node.cache_layer(ImageLayer(layer_id="L1", size_bytes=60))
    node.cache_layer(ImageLayer(layer_id="L2", size_bytes=60))

    assert node.cached_layers == {"L2"}
    assert node.cached_layer_order == ("L2",)
    assert node.cache_used_bytes == 60
