from __future__ import annotations

import asyncio
import json
import time
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import httpx
import numpy as np
import pandas as pd

from rtic.aggregate import _counter_bins, _energy_wh, aggregate_run, _segment_summary, _qc_trial
from rtic.config import Segment, load_run_config
from rtic.design import build_trials
from rtic.store import write_json
from rtic.swarm import incident_reports, parse_facts, run_swarm, score_facts
from rtic.workload import WorkloadRunner
from rtic.server import MistralServer
from rtic.campaign_report import fit_arx_demo
from rtic.campaign import trial_outcome, finalize_saved_status, recorded_active_minutes, campaign_process_running


class FakePrompts:
    def prompt(self, n_tokens, seed):
        return "word " * n_tokens

    def count(self, text):
        return len(text.split())


class Stream(httpx.AsyncByteStream):
    def __init__(self, text="done", delay=.02, usage=None):
        self.text, self.delay, self.usage = text, delay, usage

    async def __aiter__(self):
        for text in (self.text, " ", "x", "y"):
            await asyncio.sleep(self.delay)
            yield ("data: " + json.dumps({"choices": [{"text": text}]}) + "\n\n").encode()
        if self.usage:
            yield ("data: " + json.dumps({"choices": [], "usage": self.usage}) + "\n\n").encode()
        yield b"data: [DONE]\n\n"


def transport(delay=.02):
    async def handler(request):
        body = json.loads(request.content)
        return httpx.Response(200, headers={"content-type": "text/event-stream"},
            stream=Stream(delay=delay, usage={"completion_tokens": body["max_tokens"], "prompt_tokens": 8}))
    return httpx.MockTransport(handler)


class DispatcherTests(unittest.IsolatedAsyncioTestCase):
    async def test_expired_deadline_records_no_phantom_measurement(self):
        runner = WorkloadRunner("http://mock", "model", FakePrompts(), transport=transport())
        try:
            window = await runner.run_schedule([Segment("load", "closed", 1, 8, 16, 0, concurrency=1)],
                                               "t", "measure", deadline=time.perf_counter() - 1)
            self.assertEqual(window["start_perf"], window["end_perf"])
            self.assertEqual(window["segments"], [])
            swarm, rows = await run_swarm(runner, Segment("swarm", "swarm", 1, 8, 128, 0, concurrency=1),
                                         "t", incident_reports(2), deadline=time.perf_counter() - 1)
            self.assertTrue(swarm["swarm"]["timed_out"])
            self.assertFalse(swarm["swarm"]["complete"])
            self.assertEqual(rows, [])
            self.assertEqual(runner.results, [])
        finally:
            await runner.close()

    async def test_downward_cap_does_not_cancel_and_output_applies_to_new_requests(self):
        runner = WorkloadRunner("http://mock", "model", FakePrompts(), transport=transport())
        segments = [Segment("high", "closed", .05, 8, 16, 0, concurrency=4),
                    Segment("low", "closed", .1, 8, 16, 0, concurrency=1),
                    Segment("long", "closed", .06, 8, 64, 0, concurrency=2)]
        try:
            window = await runner.run_schedule(segments, "trial", "measure", drain_s=1)
        finally:
            await runner.close()
        self.assertEqual(len(window["segments"]), 3)
        self.assertGreater(runner.controls[1]["in_flight"], 1)
        self.assertTrue(all(r.status == "ok" for r in runner.results))
        self.assertTrue(all(e["in_flight"] <= 1 for e in runner.events
                            if e["event"] == "start" and e["segment_label"] == "low"))
        high = [r for r in runner.results if r.segment_label == "high"]
        self.assertTrue(any(r.end_perf > runner.controls[1]["ts_perf"] for r in high))
        self.assertTrue(all(r.max_tokens == 16 for r in high))
        self.assertTrue(any(r.max_tokens == 64 for r in runner.results))
        self.assertTrue(all(r.token_count_source == "server_usage" for r in runner.results))

    async def test_deadline_and_cancellation_are_recorded(self):
        runner = WorkloadRunner("http://mock", "model", FakePrompts(), transport=transport(delay=1))
        start = time.perf_counter()
        try:
            window = await runner.run_schedule([Segment("load", "closed", 1, 8, 16, 0, concurrency=2)],
                "trial", "measure", deadline=start + .03, drain_s=.01)
        finally:
            await runner.close()
        self.assertLess(window["end_perf"] - start, .2)
        self.assertEqual(len(runner.results), 2)
        self.assertTrue(all(r.status == "cancelled" for r in runner.results))
        self.assertEqual(runner.in_flight, 0)

    async def test_poisson_overload_is_bounded_and_drops_are_logged(self):
        runner = WorkloadRunner("http://mock", "model", FakePrompts(), transport=transport(delay=1))
        try:
            await runner.run_schedule([Segment("open", "open", .05, 8, 16, 0, arrival_rate=100000)],
                                      "trial", "measure", drain_s=.001)
        finally:
            await runner.close()
        self.assertLessEqual(len(runner.results), 64)
        self.assertTrue(any(e["event"] == "dropped_arrival" for e in runner.events))

    async def test_usage_fallback_retains_output_and_labels_proxy(self):
        async def handler(request):
            body = json.loads(request.content)
            if "stream_options" in body:
                return httpx.Response(400, json={"error": "unsupported"})
            return httpx.Response(200, headers={"content-type": "text/event-stream"}, stream=Stream(delay=0))
        runner = WorkloadRunner("http://mock", "model", FakePrompts(), transport=httpx.MockTransport(handler))
        try:
            result = await runner._request(Segment("s", "closed", 1, 8, 16, 0), "t", "measure", "w", 1, 1)
        finally:
            await runner.close()
        self.assertEqual(result.status, "ok")
        self.assertEqual(result.text, "done xy")
        self.assertEqual(result.completion_tokens, 4)
        self.assertEqual(result.token_count_source, "stream_chunks")

    async def test_swarm_executes_two_turns_and_synthesis_with_scoring(self):
        reports = incident_reports(4)
        async def handler(request):
            body = json.loads(request.content)
            prompt = json.dumps(body["messages"])
            self.assertEqual(body["chat_template_kwargs"], {"enable_thinking": False})
            gold = next((r["gold"] for r in reports if r["task_id"] in prompt), None)
            text = json.dumps(gold) if gold else "Summary complete."
            return httpx.Response(200, headers={"content-type": "text/event-stream"}, stream=Stream(text=text, delay=.001))
        runner = WorkloadRunner("http://mock", "model", FakePrompts(), transport=httpx.MockTransport(handler))
        try:
            window, rows = await run_swarm(runner, Segment("swarm", "swarm", 2, 8, 128, 0, concurrency=2), "t", reports)
        finally:
            await runner.close()
        self.assertTrue(window["swarm"]["complete"])
        self.assertEqual(window["swarm"]["correct_count"], 4)
        self.assertEqual(len(rows), 8)
        self.assertEqual(len(runner.results), 9)
        self.assertEqual(max(e["in_flight"] for e in runner.events), 2)


class AggregationTests(unittest.TestCase):
    def test_temperature_end_and_drift_ignore_empty_remainder_bins(self):
        frame = pd.DataFrame({"temp_gpu_c": [50., 51., np.nan], "duration_s": [1., 1., .0001]})
        self.assertEqual(_segment_summary(frame, "measure", {})["temp_end_c"], 51)
        info = {"windows": {"measure": {"start_perf": 0., "end_perf": 2.0001}}}
        qc = _qc_trial(pd.DataFrame(), pd.DataFrame(), pd.DataFrame(), info, frame)
        self.assertEqual(qc["temp_drift_c"], 1.)
        json.dumps(qc, allow_nan=False)

    def test_counters_preserve_interbin_increments_labels_and_reset(self):
        rows = pd.DataFrame({"ts_perf": [0, .5, 1, 1.5, 2] * 2,
            "value": [0, 5, 10, 0, 5] + [0, 10, 20, 30, 40], "labels": ["a"] * 5 + ["b"] * 5})
        np.testing.assert_allclose(_counter_bins(rows, 0, 2), [30, 25])
        self.assertAlmostEqual(_energy_wh(pd.Series([100., 100., 100.]), pd.Series([1., 1., .5])), 250 / 3600)

    def test_raw_timestamp_segments_partial_bins_and_cooldown(self):
        with TemporaryDirectory() as root:
            run = Path(root)
            raw = run / "raw/t0000"
            raw.mkdir(parents=True)
            info = {"trial": {"trial_id": "t0000", "model_label": "model", "factors": {},
                "segments": [{"label": "idle", "mode": "idle"}, {"label": "load", "mode": "closed", "concurrency": 4}]},
                "engine": {"engine_id": "e", "model": {}},
                "windows": {"measure": {"start_perf": 0, "end_perf": 2.5,
                    "segments": [{"label": "idle", "start_perf": 0, "end_perf": 1.02},
                                 {"label": "load", "start_perf": 1.02, "end_perf": 2.5}]},
                    "cooldown": {"timed_out": True}}}
            write_json(raw / "trial.json", info)
            pd.DataFrame({"trial_id": "t0000", "ts_perf": [-.1, .1, .9, 1.05, 1.8, 2.4, 2.6],
                "source": "nvml", "power_w": 100., "temp_gpu_c": 50., "throttle_mask": 0}).to_parquet(run / "telemetry.parquet")
            pd.DataFrame({"trial_id": ["t0000"], "end_perf": [1.1], "status": ["ok"],
                "completion_tokens": [16], "prompt_tokens": [8], "prompt_tokens_target": [8],
                "ttft_s": [.1], "latency_s": [.2], "tokens_per_s": [80]}).to_parquet(run / "requests.parquet")
            # The short idle segment has no Linux sample; its bins must still exist.
            pd.DataFrame({"trial_id": ["t0000"], "source": ["system"], "ts_perf": [2.0],
                          "host_cpu_pct": [10.0]}).to_parquet(run / "system.parquet")
            aggregate_run(run)
            summary = pd.read_parquet(run / "model_frame.parquet")
            self.assertEqual(summary.iloc[0].requests_completed, 0)
            self.assertEqual(summary.iloc[1].requests_completed, 1)
            self.assertAlmostEqual(summary.duration_s.sum(), 2.5)
            self.assertAlmostEqual(summary.energy_wh.sum(), 250 / 3600)
            self.assertTrue(json.loads((run / "qc.json").read_text())["t0000"]["cooldown_timed_out"])
            windows = pd.read_parquet(run / "windowed.parquet")
            self.assertTrue(windows[windows.segment_label == "idle"].host_cpu_pct.isna().all())


class DesignAndTaskTests(unittest.TestCase):
    def test_resume_guard_identifies_only_the_same_live_campaign(self):
        with patch("rtic.campaign.Path.read_bytes", return_value=b"python\0-m\0rtic\0run\0--run-id\0example\0"):
            self.assertTrue(campaign_process_running(1234, "example"))
            self.assertFalse(campaign_process_running(1234, "another"))
        with patch("rtic.campaign.Path.read_bytes", side_effect=FileNotFoundError):
            self.assertFalse(campaign_process_running(1234, "example"))

    def test_resume_budget_includes_uncheckpointed_activity_but_excludes_downtime(self):
        with TemporaryDirectory() as root:
            run = Path(root); raw = run / "raw/t0000"; raw.mkdir(parents=True)
            (raw / "request_events.jsonl").write_text(json.dumps({"ts_unix": 2500}) + '\n{"partial":')
            meta = {"clock_anchor": {"ts_unix": 0}}
            status = {"session_started_unix": 1000, "active_minutes_before_session": 10,
                      "elapsed_minutes": 20}
            self.assertEqual(recorded_active_minutes(run, meta, status), 35)

    def test_deadline_partial_work_is_not_classified_as_complete(self):
        trial = {"trial_id": "t0000", "segments": [{"duration_s": 30}] * 5, "factors": {"kind": "controls"}}
        segments = [{"start_perf": i * 30, "end_perf": (i + 1) * 30} for i in range(5)]
        self.assertEqual(trial_outcome(trial, {"measure": {"segments": segments}}), "ok")
        segments[-1]["end_perf"] = 140
        windows = {"measure": {"segments": segments}}
        self.assertEqual(trial_outcome(trial, windows), "partial_control_schedule")
        swarm = {"factors": {"kind": "swarm"}}
        self.assertEqual(trial_outcome(swarm, {"measure": {"swarm": {"complete": False, "timed_out": True}}}), "partial_swarm_timeout")
        with TemporaryDirectory() as root:
            run = Path(root); raw = run / "raw/t0000"; raw.mkdir(parents=True)
            write_json(raw / "trial.json", {"trial": trial, "windows": windows})
            write_json(run / "meta.json", {"trials": [trial]})
            write_json(run / "run.json", {"status": "completed", "finished": "2026-11-22T20:00:00+00:00", "deadline_unix": 1})
            status = finalize_saved_status(run)
            self.assertEqual(status["status"], "budget_exhausted")
            self.assertEqual(status["partial_trials"], ["t0000"])
            self.assertEqual(status["completed_trials"], 0)

    def test_explicit_uqff_cache_view_omits_incomplete_manifest(self):
        config = load_run_config("configs/preliminary_control_swarm.yaml")
        with TemporaryDirectory() as root:
            snapshot = Path(root) / "snapshot"
            snapshot.mkdir()
            (snapshot / "uqff_report.json").write_text('{"outputs":{"missing":"missing.uqff"}}')
            (snapshot / "q4k-0.uqff").write_bytes(b"cached shard")
            with patch("rtic.server.cached_snapshot", return_value=snapshot):
                server = MistralServer(config.engines[1], config.server, Path(root) / "run/server.log", port=1234)
                try:
                    self.assertFalse((server.model_path / "uqff_report.json").exists())
                    self.assertEqual((server.model_path / "q4k-0.uqff").read_bytes(), b"cached shard")
                    self.assertTrue((snapshot / "uqff_report.json").exists())
                finally:
                    server.stop()

    def test_arx_demo_evaluates_second_repetition_without_trial_boundary_lags(self):
        rows = []
        for rep in (1, 2):
            y = 100.0
            inputs = [1] * 20 + [4] * 20 + [1] * 20 + [8] * 20 + [1] * 20
            for index, value in enumerate(inputs):
                rows.append({"model_label": "model", "control_axis": "concurrency", "concurrency": value,
                    "trial_id": f"t{rep}", "rep": rep, "duration_s": 1.0,
                    "t_rel_s": index, "power_w": y})
                y = 10 + .8 * y + 5 * value
        result = fit_arx_demo(pd.DataFrame(rows))[0]
        self.assertEqual(result["n_train"], 99)
        self.assertEqual(result["n_test"], 99)
        self.assertLess(result["test_rmse"], 1e-9)
        self.assertAlmostEqual(result["a"], .8)
        self.assertAlmostEqual(result["b"], 5)

    def test_campaign_coverage_precedes_repetition_and_is_reproducible(self):
        trials = build_trials(load_run_config("configs/preliminary_control_swarm.yaml"))
        self.assertEqual(len(trials), 48)
        self.assertTrue(all(t.rep == 1 for t in trials[:24]))
        self.assertTrue(all(t.factors["kind"] == "controls" for t in trials[:9]))
        self.assertEqual(len({t.model_label for t in trials[:9]}), 3)
        self.assertEqual(incident_reports(), incident_reports())

    def test_scoring_invalid_missing_and_incorrect_facts(self):
        gold = incident_reports(1)[0]["gold"]
        self.assertTrue(score_facts(json.dumps(gold), gold)["correct"])
        self.assertIsNone(parse_facts("not JSON"))
        self.assertFalse(score_facts('{"incident_id":"x"}', gold)["valid"])
        self.assertFalse(score_facts(json.dumps({**gold, "severity": "wrong"}), gold)["correct"])


if __name__ == "__main__":
    unittest.main()
