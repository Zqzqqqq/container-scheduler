from foundation.metrics import DeploymentAccounting


def test_deployment_accounting_accumulates_resource_time_cost_over_elapsed_time():
    accounting = DeploymentAccounting()

    accounting.record_instances(
        service_id="svc-a",
        node_id=1,
        count=1,
        cpu_units=2,
        memory_mb=1_000,
        storage_mb=1_000,
    )
    accounting.sync_resource_time(500.0)

    assert accounting.resource_cost == 4.0
    assert accounting.resource_time_cost == 2.0

    accounting.release_instances(
        service_id="svc-a",
        node_id=1,
        count=1,
        cpu_units=2,
        memory_mb=1_000,
        storage_mb=1_000,
    )
    accounting.sync_resource_time(1_000.0)

    assert accounting.resource_time_cost == 2.0
    assert accounting.resource_footprint_final == 0.0
