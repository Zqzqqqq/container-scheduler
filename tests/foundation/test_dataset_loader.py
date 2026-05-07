from pathlib import Path

from foundation.datasets import load_job_type_definitions, load_service_definitions, resolve_data_paths


def test_resolve_data_paths_uses_repo_data_root():
    repo_root = Path(__file__).resolve().parents[2]
    paths = resolve_data_paths(repo_root / "data")
    assert paths.services.exists()
    assert paths.users.exists()
    assert paths.edge_servers.exists()


def test_load_service_definitions_returns_requested_count():
    repo_root = Path(__file__).resolve().parents[2]
    paths = resolve_data_paths(repo_root / "data")
    services = load_service_definitions(paths, 3)
    assert len(services) == 3
    assert all(service.image_layers for service in services)


def test_resolve_data_paths_supports_env_override(monkeypatch, tmp_path):
    data_root = tmp_path / "shared-data"
    processed = data_root / "processed"
    processed.mkdir(parents=True)
    (data_root / "edge_servers_cbd.csv").write_text("LONGITUDE,LATITUDE\n1,1\n", encoding="utf-8")
    (data_root / "users.csv").write_text("Longitude,Latitude\n1,1\n", encoding="utf-8")
    (processed / "services_real.csv").write_text("service_id,total_calls\nM0,1\n", encoding="utf-8")
    (processed / "job_types_real.csv").write_text(
        "job_type,task_sequence,timeout,frequency,avg_rt\nJob1,M0,3000,1,0.0\n",
        encoding="utf-8",
    )
    (processed / "call_graph.csv").write_text("caller,callee\n", encoding="utf-8")
    (processed / "service_type_layers.json").write_text('{"default":["L_APP_{service_id}"]}', encoding="utf-8")

    monkeypatch.setenv("CONTAINER_MIGRATION_DATA_DIR", str(data_root))

    paths = resolve_data_paths()

    assert paths.root == data_root.resolve()
    assert paths.services == (processed / "services_real.csv").resolve()


def test_load_job_type_definitions_preserves_parallel_stages():
    repo_root = Path(__file__).resolve().parents[2]
    paths = resolve_data_paths(repo_root / "data")

    job_types = load_job_type_definitions(paths, {"M5", "M11", "M7", "M1"})
    parallel_job = next(job for job in job_types if job.job_type_id == "Job2")

    assert parallel_job.stage_service_ids() == (("M5",), ("M11", "M7"))
    assert parallel_job.service_sequence == ("M5", "M11", "M7")
    assert parallel_job.task_by_id("task_1").predecessors == ("task_0",)
    assert parallel_job.task_by_id("task_2").predecessors == ("task_0",)
