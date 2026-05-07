from foundation.workload import build_arrival_generator


def test_time_varying_arrival_generator_produces_variable_intervals():
    generator = build_arrival_generator(pattern="time_varying", start_ms=5, base_interval_ms=50, seed=17)

    samples = [generator.next_interval_ms() for _ in range(8)]

    assert samples[0] == 5
    assert len(set(samples[1:])) > 1
