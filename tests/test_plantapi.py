"""Pure-logic tests for plantapi: no GPU, no server, no network."""

import pytest

from plantapi import PlantAction, PlantConfig, Segment, run_schedule
from plantapi.plant import MistralRSBackend, _make_backend

CFG = PlantConfig(model_id="org/model", kv_cache="1GiB", max_model_len=2048)


def test_command_build():
    command = MistralRSBackend().command(CFG, 8080)
    assert command[:2] == ["mistralrs", "serve"]
    assert "--max-seqs" in command and "32" in command
    assert command[command.index("-m") + 1] == "org/model"
    assert command[command.index("--port") + 1] == "8080"
    assert command[command.index("--max-model-len") + 1] == "2048"
    assert command[command.index("--kv-cache") + 1] == "1GiB"


def test_command_optional_flags():
    bare = PlantConfig(model_id="org/model")
    command = MistralRSBackend().command(bare, 9000)
    assert "--max-model-len" not in command
    assert "--kv-cache" not in command
    assert "--gpu-memory-utilization" not in command
    uqff = PlantConfig(model_id="org/model", from_uqff="q4k.uqff", gpu_memory_utilization=0.9)
    command = MistralRSBackend().command(uqff, 9000)
    assert command[command.index("--from-uqff") + 1] == "q4k.uqff"
    assert command[command.index("--gpu-memory-utilization") + 1] == "0.9"


def test_scheduler_knobs_reported_unapplied():
    action = PlantAction(max_active_seqs=8, spec_tokens=2, power_limit_w=200)
    unapplied = MistralRSBackend().apply_scheduler(CFG, action)
    assert unapplied == {"max_active_seqs": 8, "spec_tokens": 2}


def test_hardware_only_action_applies_cleanly():
    assert MistralRSBackend().apply_scheduler(CFG, PlantAction(power_limit_w=200)) == {}


def test_unknown_engine_rejected():
    with pytest.raises(ValueError, match="unknown engine"):
        _make_backend("tensorrt")


def test_segment_validation():
    idle = [Segment(label="a", duration_s=0.05, mode="open", arrival_rate=0.0)]
    run_schedule("http://127.0.0.1:1", None, idle, drain_s=0.1)  # valid: no requests launched
    with pytest.raises(ValueError, match="positive-duration"):
        run_schedule("http://127.0.0.1:1", None, [Segment(label="a", duration_s=0)])
    with pytest.raises(ValueError, match="unsupported segment mode"):
        run_schedule("http://127.0.0.1:1", None, [Segment(label="a", duration_s=1, mode="idle")])
    with pytest.raises(ValueError, match="concurrency"):
        run_schedule(
            "http://127.0.0.1:1", None, [Segment(label="a", duration_s=1, concurrency=0)]
        )
    with pytest.raises(ValueError, match="arrival rate"):
        run_schedule(
            "http://127.0.0.1:1", None,
            [Segment(label="a", duration_s=1, mode="open", arrival_rate=-1.0)],
        )


def test_open_loop_admission_counts_drops_at_capacity(monkeypatch):
    import asyncio
    from types import SimpleNamespace

    from plantapi import workload

    now = 0.0
    sleep = asyncio.sleep

    async def advance(delay):
        nonlocal now
        now += delay
        await sleep(0)

    async def keep_pending(*args):
        await asyncio.Future()

    monkeypatch.setattr(workload, "time", SimpleNamespace(perf_counter=lambda: now, time=lambda: now))
    monkeypatch.setattr(workload.asyncio, "sleep", advance)
    monkeypatch.setattr(workload._Runner, "_request", keep_pending)
    _, _, controls = run_schedule(
        "http://127.0.0.1:1", None,
        [Segment("busy", 0.03, mode="open", arrival_rate=10000),
         Segment("idle", 0.01, mode="open", arrival_rate=0)],
        drain_s=0,
        seed=13,
    )
    busy, idle = controls
    assert busy["admitted"] == 64
    assert busy["dropped"] > 0
    assert busy["attempted"] == busy["admitted"] + busy["dropped"]
    assert idle["attempted"] == idle["admitted"] == idle["dropped"] == 0


def test_metrics_scrape_rows_share_the_collector_timestamp():
    import httpx

    from plantapi.collector import Collector, _MetricsSampler

    collector = Collector()
    collector.set_context(trial_id="one", phase="measure", segment_label="block_01")
    sampler = _MetricsSampler("http://127.0.0.1:1", 5, collector)
    sampler._client.close()
    transport = httpx.MockTransport(lambda _: httpx.Response(
        200, text='http_requests_in_flight 4\nmistralrs_running{model="test"} 3\nignored_metric 8\n'
    ))
    with httpx.Client(transport=transport) as client:
        sampler._client = client
        stamp = collector.stamp()
        rows = sampler._scrape(stamp)
    assert [row["name"] for row in rows] == ["http_requests_in_flight", "mistralrs_running"]
    assert sampler.latest == {"http_requests_in_flight": 4}
    assert all(all(row[field] == value for field, value in stamp.items()) for row in rows)


def test_labeled_request_gauges_sum_completion_requests():
    import httpx

    from plantapi.collector import Collector, _MetricsSampler

    collector = Collector()
    sampler = _MetricsSampler("http://127.0.0.1:1", 5, collector)
    sampler._client.close()
    gauges = '''http_requests_in_flight{path="/v1/models",method="GET"} 1
http_requests_in_flight{method="POST",path="/v1/completions",model="test"} 4
http_requests_in_flight{method="POST",path="/v1/chat/completions",model="test"} 2
'''
    transport = httpx.MockTransport(lambda _: httpx.Response(200, text=gauges))
    with httpx.Client(transport=transport) as client:
        sampler._client = client
        assert len(sampler._scrape(collector.stamp())) == 3
    assert sampler.latest["http_requests_in_flight"] == 6
