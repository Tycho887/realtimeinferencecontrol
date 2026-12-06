"""Workload generation: token-exact prompts and closed/open admission schedules.

Client-side counterpart to the plant API: drives requests against a running
engine's OpenAI-compatible endpoint and measures per-request latency
(TTFT/ITL/throughput) from the stream.
"""

from __future__ import annotations

import asyncio
import json
import math
import os
import random
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import httpx
from tokenizers import Tokenizer


WORDS = (
    "the quick brown fox jumps over lazy dog data model control system gpu power thermal "
    "inference request token sequence context batch latency throughput experiment telemetry "
    "voltage clock temperature fan energy scheduler queue cache memory kernel tensor matrix"
).split()


def cached_model_snapshot(model_id: str) -> Path | None:
    """Locate a cached HF snapshot without a network lookup."""
    local = Path(model_id).expanduser()
    if local.is_dir():
        return local.resolve()
    hub = Path(
        os.environ.get(
            "HF_HUB_CACHE",
            os.environ.get(
                "HUGGINGFACE_HUB_CACHE",
                str(Path(os.environ.get("HF_HOME", str(Path.home() / ".cache/huggingface"))) / "hub"),
            ),
        )
    )
    model = hub / ("models--" + model_id.replace("/", "--"))
    reference = model / "refs/main"
    if reference.is_file():
        snapshot = model / "snapshots" / reference.read_text().strip()
        if snapshot.is_dir():
            return snapshot
    snapshots = sorted((model / "snapshots").glob("*"))
    return snapshots[-1] if snapshots else None


def _prompt_text(tokenizer: Tokenizer, target: int, seed: int) -> str:
    rng = random.Random(seed)
    text = " ".join(rng.choice(WORDS) for _ in range(max(8, target + 8)))
    ids = tokenizer.encode(text, add_special_tokens=False).ids
    if len(ids) > target:
        ids = ids[:target]
    text = tokenizer.decode(ids, skip_special_tokens=True)
    for _ in range(12):
        ids = tokenizer.encode(text, add_special_tokens=False).ids
        if len(ids) == target:
            return text
        if len(ids) > target:
            ids = ids[:target]
            text = tokenizer.decode(ids, skip_special_tokens=True)
        else:
            text = text + " " + " ".join(rng.choice(WORDS) for _ in range(target - len(ids) + 1))
    return text


class PromptFactory:
    def __init__(self, tokenizer_id: str) -> None:
        snapshot = cached_model_snapshot(tokenizer_id)
        tokenizer_file = snapshot / "tokenizer.json" if snapshot else Path(tokenizer_id)
        self.tokenizer = (
            Tokenizer.from_file(str(tokenizer_file))
            if tokenizer_file.is_file()
            else Tokenizer.from_pretrained(tokenizer_id)
        )
        self._cache: dict[tuple[int, int], str] = {}

    def prompt(self, n_tokens: int, seed: int) -> str:
        key = (n_tokens, seed)
        if key not in self._cache:
            self._cache[key] = _prompt_text(self.tokenizer, n_tokens, seed)
        return self._cache[key]

    def count(self, text: str) -> int:
        return len(self.tokenizer.encode(text, add_special_tokens=False).ids)


@dataclass(frozen=True)
class Segment:
    """One phase of a workload schedule.

    mode "closed": keep `concurrency` requests in flight.
    mode "open": Poisson arrivals at `arrival_rate` requests/s (0 = idle).
    """

    label: str
    duration_s: float
    mode: str = "closed"
    prompt_tokens: int = 512
    max_tokens: int = 32
    temperature: float = 0.0
    concurrency: int | None = None
    arrival_rate: float | None = None


@dataclass
class RequestResult:
    trial_id: str
    phase: str
    segment_label: str
    worker_id: str
    request_index: int
    prompt_tokens_target: int
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    start_perf: float = 0.0
    end_perf: float = 0.0
    first_token_perf: float | None = None
    start_unix: float = 0.0
    end_unix: float = 0.0
    ttft_s: float | None = None
    latency_s: float | None = None
    itl_mean_ms: float | None = None
    itl_p95_ms: float | None = None
    tokens_per_s: float | None = None
    temperature: float = 0.0
    max_tokens: int = 0
    seed: int | None = None
    status: str = "ok"
    error: str = ""
    finish_reason: str = ""
    request_id: str = ""


def validate_segments(segments: list[Segment]) -> None:
    if not segments or any(not math.isfinite(s.duration_s) or s.duration_s <= 0 for s in segments):
        raise ValueError("schedule must contain positive-duration segments")
    for segment in segments:
        if segment.mode not in {"closed", "open"}:
            raise ValueError(f"unsupported segment mode: {segment.mode!r}")
        if segment.mode == "closed":
            concurrency = segment.concurrency if segment.concurrency is not None else 1
            if not 1 <= concurrency <= 64:
                raise ValueError("concurrency must be between 1 and 64")
        rate = segment.arrival_rate or 0
        if segment.mode == "open" and (not math.isfinite(rate) or rate < 0):
            raise ValueError("arrival rate must be finite and nonnegative")


def _itl_stats(times: list[float]) -> tuple[float | None, float | None]:
    if len(times) < 2:
        return None, None
    gaps = [(b - a) * 1000.0 for a, b in zip(times, times[1:])]
    gaps_sorted = sorted(gaps)
    index = min(len(gaps_sorted) - 1, int(round(0.95 * (len(gaps_sorted) - 1))))
    return sum(gaps) / len(gaps), gaps_sorted[index]


class _Runner:
    def __init__(
        self,
        url: str,
        prompt_factory: PromptFactory,
        seed: int,
        request_timeout_s: float,
    ) -> None:
        self.url = url.rstrip("/")
        self.prompt_factory = prompt_factory
        self.seed = seed
        self.request_timeout_s = request_timeout_s
        self.results: list[RequestResult] = []
        self.warnings: list[str] = []
        self.in_flight = 0
        self._request_index = 0
        self._client = httpx.AsyncClient(
            timeout=httpx.Timeout(request_timeout_s, connect=10.0),
            limits=httpx.Limits(max_connections=64, max_keepalive_connections=64),
        )

    async def close(self) -> None:
        await self._client.aclose()

    async def _stream(self, body: dict[str, Any], result: RequestResult) -> None:
        token_times: list[float] = []
        usage: dict[str, Any] | None = None
        async with self._client.stream("POST", f"{self.url}/v1/completions", json=body) as response:
            response.raise_for_status()
            async for raw_line in response.aiter_lines():
                line = raw_line.strip()
                if not line.startswith("data:"):
                    continue
                data_text = line.removeprefix("data:").strip()
                if data_text == "[DONE]":
                    break
                try:
                    chunk = json.loads(data_text)
                except ValueError:
                    continue
                if chunk.get("usage"):
                    usage = chunk["usage"]
                choices = chunk.get("choices") or []
                if not choices:
                    continue
                choice = choices[0]
                result.finish_reason = choice.get("finish_reason") or result.finish_reason
                if choice.get("text"):
                    now = time.perf_counter()
                    if result.first_token_perf is None:
                        result.first_token_perf = now
                    token_times.append(now)
        if usage:
            if usage.get("prompt_tokens") is not None:
                result.prompt_tokens = int(usage["prompt_tokens"])
            if usage.get("completion_tokens") is not None:
                result.completion_tokens = int(usage["completion_tokens"])
        else:
            result.completion_tokens = len(token_times)
            result.prompt_tokens = self.prompt_factory.count(body["prompt"])
        result.itl_mean_ms, result.itl_p95_ms = _itl_stats(token_times)

    async def _request(
        self,
        segment: Segment,
        trial_id: str,
        phase: str,
        worker_id: str,
        request_index: int,
    ) -> RequestResult:
        seed = self.seed + request_index
        result = RequestResult(
            trial_id=trial_id,
            phase=phase,
            segment_label=segment.label,
            worker_id=worker_id,
            request_index=request_index,
            prompt_tokens_target=segment.prompt_tokens,
            temperature=segment.temperature,
            max_tokens=segment.max_tokens,
            seed=seed,
            request_id=uuid.uuid4().hex,
        )
        body = {
            "model": "default",
            "prompt": self.prompt_factory.prompt(segment.prompt_tokens, seed),
            "max_tokens": segment.max_tokens,
            "temperature": segment.temperature,
            "top_p": 1.0,
            "top_k": 40,
            "seed": seed,
            "ignore_eos": True,
            "stream": True,
            "stream_options": {"include_usage": True},
        }
        result.start_perf = time.perf_counter()
        result.start_unix = time.time()
        self.in_flight += 1
        try:
            await asyncio.wait_for(self._stream(body, result), timeout=self.request_timeout_s)
        except httpx.HTTPStatusError as exc:
            if exc.response.status_code == 400:
                # Engine rejected an optional field; retry with a minimal body.
                minimal = {
                    key: value
                    for key, value in body.items()
                    if key not in {"stream_options", "seed", "top_p", "top_k"}
                }
                try:
                    remaining = self.request_timeout_s - (time.perf_counter() - result.start_perf)
                    await asyncio.wait_for(self._stream(minimal, result), timeout=max(0.001, remaining))
                except asyncio.CancelledError:
                    result.status = "cancelled"
                    raise
                except Exception as inner:
                    result.status = "error"
                    result.error = repr(inner)
            else:
                result.status = "error"
                result.error = repr(exc)
        except asyncio.CancelledError:
            result.status = "cancelled"
            raise
        except Exception as exc:
            result.status = "error"
            result.error = repr(exc)
        finally:
            result.end_perf = time.perf_counter()
            result.end_unix = time.time()
            result.latency_s = result.end_perf - result.start_perf
            if result.first_token_perf is not None:
                result.ttft_s = result.first_token_perf - result.start_perf
            if result.completion_tokens is None:
                result.completion_tokens = 0
            if result.tokens_per_s is None and result.completion_tokens and result.latency_s:
                result.tokens_per_s = result.completion_tokens / result.latency_s
            self.results.append(result)
            self.in_flight -= 1
        return result

    async def run(
        self,
        segments: list[Segment],
        trial_id: str,
        phase: str,
        *,
        drain_s: float,
        on_transition: Callable[[Segment, float], None] | None,
    ) -> tuple[dict[str, Any], list[dict[str, Any]]]:
        """Apply a continuous admission schedule; never drain between segments."""
        started = time.perf_counter()
        scheduled = started
        pending: set[asyncio.Task] = set()
        windows: list[dict[str, Any]] = []
        controls: list[dict[str, Any]] = []
        rng = random.Random(self.seed)

        def done(task: asyncio.Task) -> None:
            pending.discard(task)
            if not task.cancelled() and task.exception():
                self.warnings.append(repr(task.exception()))

        def launch(segment: Segment) -> None:
            self._request_index += 1
            task = asyncio.create_task(
                self._request(segment, trial_id, phase, f"w{self._request_index % 64}", self._request_index)
            )
            pending.add(task)
            task.add_done_callback(done)

        try:
            for segment in segments:
                actual = time.perf_counter()
                stop = scheduled + segment.duration_s
                if windows:
                    windows[-1]["end_perf"] = actual
                windows.append(
                    {"label": segment.label, "start_perf": actual, "scheduled_start_perf": scheduled}
                )
                control = {
                    "trial_id": trial_id,
                    "phase": phase,
                    "segment_label": segment.label,
                    "ts_perf": actual,
                    "ts_unix": time.time(),
                    "scheduled_perf": scheduled,
                    "lateness_ms": 1000 * (actual - scheduled),
                    "mode": segment.mode,
                    "concurrency": segment.concurrency,
                    "arrival_rate": segment.arrival_rate,
                    "prompt_tokens": segment.prompt_tokens,
                    "max_tokens": segment.max_tokens,
                    "temperature": segment.temperature,
                    "in_flight": self.in_flight,
                    "attempted": 0,
                    "admitted": 0,
                    "dropped": 0,
                }
                controls.append(control)
                if on_transition:
                    on_transition(segment, actual)
                rate = segment.arrival_rate or 0
                next_arrival = actual + rng.expovariate(rate) if segment.mode == "open" and rate else math.inf
                while True:
                    now = time.perf_counter()
                    if segment.mode == "closed":
                        while now < stop and len(pending) < min(64, segment.concurrency or 1):
                            control["attempted"] += 1
                            control["admitted"] += 1
                            launch(segment)
                    else:
                        while next_arrival <= now and next_arrival < stop:
                            control["attempted"] += 1
                            if now < stop and len(pending) < 64:
                                control["admitted"] += 1
                                launch(segment)
                            else:
                                control["dropped"] += 1
                            next_arrival += rng.expovariate(rate)
                    if now >= stop:
                        break
                    await asyncio.sleep(min(0.01, max(0.0, stop - time.perf_counter())))
                scheduled += segment.duration_s
            ended = time.perf_counter()
            if windows:
                windows[-1]["end_perf"] = ended
            else:
                ended = started
        finally:
            if pending:
                _, unfinished = await asyncio.wait(pending, timeout=drain_s)
                for task in unfinished:
                    task.cancel()
                await asyncio.gather(*list(pending), return_exceptions=True)
        window = {
            "start_perf": started,
            "end_perf": ended,
            "segments": windows,
            "drain_end_perf": time.perf_counter(),
            "warnings": list(self.warnings),
        }
        return window, controls


async def run_schedule_async(
    url: str,
    prompt_factory: PromptFactory,
    segments: list[Segment],
    *,
    seed: int = 0,
    trial_id: str = "",
    phase: str = "measure",
    drain_s: float = 30.0,
    request_timeout_s: float = 60.0,
    on_transition: Callable[[Segment, float], None] | None = None,
) -> tuple[dict[str, Any], list[RequestResult], list[dict[str, Any]]]:
    """Run a segment schedule against `url`; returns (window, requests, controls)."""
    validate_segments(segments)
    runner = _Runner(url, prompt_factory, seed, request_timeout_s)
    try:
        window, controls = await runner.run(
            segments, trial_id, phase, drain_s=drain_s, on_transition=on_transition
        )
        return window, list(runner.results), controls
    finally:
        await runner.close()


def run_schedule(
    url: str,
    prompt_factory: PromptFactory,
    segments: list[Segment],
    **kwargs: Any,
) -> tuple[dict[str, Any], list[RequestResult], list[dict[str, Any]]]:
    """Synchronous wrapper around `run_schedule_async`."""
    return asyncio.run(run_schedule_async(url, prompt_factory, segments, **kwargs))
