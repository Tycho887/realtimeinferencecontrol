from __future__ import annotations

import asyncio
import json
import random
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import httpx
from tokenizers import Tokenizer

from .config import Segment
from .cache import cached_snapshot


WORDS = (
    "the quick brown fox jumps over lazy dog data model control system gpu power thermal "
    "inference request token sequence context batch latency throughput experiment telemetry "
    "voltage clock temperature fan energy scheduler queue cache memory kernel tensor matrix"
).split()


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
        snapshot = cached_snapshot(tokenizer_id)
        tokenizer_file = snapshot / "tokenizer.json" if snapshot else Path(tokenizer_id)
        self.tokenizer = (Tokenizer.from_file(str(tokenizer_file)) if tokenizer_file.is_file()
                          else Tokenizer.from_pretrained(tokenizer_id))
        self._cache: dict[tuple[int, int], str] = {}

    def prompt(self, n_tokens: int, seed: int) -> str:
        key = (n_tokens, seed)
        if key not in self._cache:
            self._cache[key] = _prompt_text(self.tokenizer, n_tokens, seed)
        return self._cache[key]

    def count(self, text: str) -> int:
        return len(self.tokenizer.encode(text, add_special_tokens=False).ids)


@dataclass
class RequestResult:
    trial_id: str
    phase: str
    segment_label: str
    model_label: str
    worker_id: str
    request_index: int
    prompt_tokens_target: int
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    completion_chunks: int = 0
    start_perf: float = 0.0
    first_token_perf: float | None = None
    end_perf: float = 0.0
    ttft_s: float | None = None
    latency_s: float | None = None
    itl_mean_ms: float | None = None
    itl_p95_ms: float | None = None
    tokens_per_s: float | None = None
    status: str = "ok"
    error: str = ""
    error_body: str = ""
    temperature: float = 0.0
    top_p: float = 1.0
    top_k: int = 0
    max_tokens: int = 0
    seed: int | None = None
    body_mode: str = "full"
    usage: dict[str, Any] = field(default_factory=dict)
    request_id: str = ""
    text: str = ""
    token_count_source: str = "stream_chunks"
    start_unix: float = 0.0
    end_unix: float = 0.0
    task_id: str = ""
    turn: str = ""
    finish_reason: str = ""
    reasoning_text: str = ""


def _itl_stats(times: list[float]) -> tuple[float | None, float | None]:
    if len(times) < 2:
        return None, None
    gaps = [(b - a) * 1000.0 for a, b in zip(times, times[1:])]
    gaps_sorted = sorted(gaps)
    mean = sum(gaps) / len(gaps)
    index = min(len(gaps_sorted) - 1, int(round(0.95 * (len(gaps_sorted) - 1))))
    return mean, gaps_sorted[index]


class WorkloadRunner:
    def __init__(self, url: str, model_label: str, prompt_factory: PromptFactory, seed: int = 0,
                 request_timeout_s: float = 60.0, event_sink=None, transport=None) -> None:
        self.url = url.rstrip("/")
        self.model_label = model_label
        self.prompt_factory = prompt_factory
        self.seed = seed
        self.results: list[RequestResult] = []
        self.warnings: list[str] = []
        self.events: list[dict[str, Any]] = []
        self.controls: list[dict[str, Any]] = []
        self.event_sink = event_sink
        self.in_flight = 0
        self._request_index = 0
        self._usage_supported = True
        self.request_timeout_s = request_timeout_s
        self._client = httpx.AsyncClient(
            timeout=httpx.Timeout(request_timeout_s, connect=10.0),
            limits=httpx.Limits(max_connections=64, max_keepalive_connections=64),
            transport=transport,
        )

    def event(self, event: str, trial_id: str, phase: str, segment_label: str, **values) -> None:
        row = {"event": event, "trial_id": trial_id, "phase": phase,
               "segment_label": segment_label, "model_label": self.model_label,
               "ts_perf": time.perf_counter(), "ts_unix": time.time(),
               "in_flight": self.in_flight, **values}
        self.events.append(row)
        if self.event_sink:
            self.event_sink(row)

    async def close(self) -> None:
        await self._client.aclose()

    async def _request(
        self,
        segment: Segment,
        trial_id: str,
        phase: str,
        worker_id: str,
        request_index: int,
        seed: int | None,
        *, prompt: str | None = None, messages: list[dict[str, str]] | None = None,
        ignore_eos: bool = True, task_id: str = "", turn: str = "",
    ) -> RequestResult:
        prompt = prompt if prompt is not None else self.prompt_factory.prompt(segment.prompt_tokens, self.seed + request_index)
        result = RequestResult(
            trial_id=trial_id,
            phase=phase,
            segment_label=segment.label,
            model_label=self.model_label,
            worker_id=worker_id,
            request_index=request_index,
            prompt_tokens_target=segment.prompt_tokens,
            temperature=segment.temperature,
            max_tokens=segment.max_tokens,
            seed=seed,
            top_k=40,
            request_id=uuid.uuid4().hex, task_id=task_id, turn=turn,
        )
        body = {
            "model": "default",
            "prompt": prompt,
            "max_tokens": segment.max_tokens,
            "temperature": segment.temperature,
            "top_p": 1.0,
            "top_k": 40,
            "seed": seed,
            "ignore_eos": ignore_eos,
            "stream": True,
        }
        if messages is not None:
            body.pop("prompt")
            body["messages"] = messages
            body["chat_template_kwargs"] = {"enable_thinking": False}
        if self._usage_supported:
            body["stream_options"] = {"include_usage": True}
        result.start_perf = time.perf_counter()
        result.start_unix = time.time()
        self.in_flight += 1
        self.event("start", trial_id, phase, segment.label, request_id=result.request_id,
                   request_index=request_index, max_tokens=segment.max_tokens,
                   prompt_tokens_target=segment.prompt_tokens, task_id=task_id, turn=turn)
        try:
            await asyncio.wait_for(self._stream(body, result), timeout=self.request_timeout_s)
        except httpx.HTTPStatusError as exc:
            if exc.response.status_code == 400 and result.body_mode == "full":
                result.body_mode = "minimal"
                self._usage_supported = False
                minimal = {key: value for key, value in body.items()
                           if key not in {"stream_options", "seed", "top_p", "top_k"}}
                try:
                    await asyncio.wait_for(self._stream(minimal, result),
                        timeout=max(.001, self.request_timeout_s - (time.perf_counter() - result.start_perf)))
                except asyncio.CancelledError:
                    result.status = "cancelled"
                    result.error = "request cancelled at drainage deadline"
                    raise
                except Exception as inner:
                    result.status = "error"
                    result.error = repr(inner)
                    self.warnings.append(f"request failed after minimal retry: {inner!r}")
            else:
                result.status = "error"
                result.error = repr(exc)
                try:
                    result.error_body = exc.response.text[:500]
                except Exception:
                    pass
        except asyncio.CancelledError:
            result.status = "cancelled"
            result.error = "request cancelled at drainage deadline"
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
                result.completion_tokens = result.completion_chunks
            if result.tokens_per_s is None and result.completion_tokens and result.latency_s:
                result.tokens_per_s = result.completion_tokens / result.latency_s
            self.results.append(result)
            self.in_flight -= 1
            self.event("finish", trial_id, phase, segment.label, request_id=result.request_id,
                       status=result.status, completion_tokens=result.completion_tokens,
                       token_count_source=result.token_count_source, task_id=task_id, turn=turn)
        return result

    async def _stream(self, body: dict[str, Any], result: RequestResult) -> None:
        token_times: list[float] = []
        usage: dict[str, Any] | None = None
        endpoint = "chat/completions" if "messages" in body else "completions"
        async with self._client.stream("POST", f"{self.url}/v1/{endpoint}", json=body) as response:
            response.raise_for_status()
            content_type = response.headers.get("content-type", "")
            if "text/event-stream" not in content_type:
                payload = await response.aread()
                data = json.loads(payload)
                choice = (data.get("choices") or [{}])[0]
                text = choice.get("text") or (choice.get("message") or {}).get("content", "")
                result.text = text
                result.reasoning_text = (choice.get("message") or {}).get("reasoning_content") or ""
                result.completion_chunks = 1 if text else 0
                usage = data.get("usage")
                result.first_token_perf = time.perf_counter()
                token_times.append(result.first_token_perf)
                if text:
                    self.event("chunk", result.trial_id, result.phase, result.segment_label,
                               request_id=result.request_id, task_id=result.task_id, turn=result.turn)
            else:
                async for raw_line in response.aiter_lines():
                    line = raw_line.strip()
                    if not line or line.startswith(":"):
                        continue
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
                    delta = choice.get("delta") or {}
                    reasoning = delta.get("reasoning_content") or delta.get("reasoning")
                    if reasoning:
                        result.reasoning_text += reasoning
                        self.event("reasoning_chunk", result.trial_id, result.phase, result.segment_label,
                                   request_id=result.request_id, task_id=result.task_id, turn=result.turn)
                    text = choice.get("text")
                    if text is None:
                        delta = choice.get("delta") or {}
                        text = delta.get("content")
                    if text:
                        result.text += text
                        now = time.perf_counter()
                        if result.first_token_perf is None:
                            result.first_token_perf = now
                        token_times.append(now)
                        result.completion_chunks = len(token_times)
                        self.event("chunk", result.trial_id, result.phase, result.segment_label,
                                   request_id=result.request_id, task_id=result.task_id, turn=result.turn)
        result.completion_chunks = len(token_times)
        if usage:
            result.usage = usage
            if usage.get("prompt_tokens") is not None:
                result.prompt_tokens = int(usage["prompt_tokens"])
            if usage.get("completion_tokens") is not None:
                result.completion_tokens = int(usage["completion_tokens"])
                result.token_count_source = "server_usage"
        else:
            result.completion_tokens = result.completion_chunks
            local_text = body.get("prompt") or "\n".join(m["content"] for m in body.get("messages", []))
            result.prompt_tokens = self.prompt_factory.count(local_text)
        mean, p95 = _itl_stats(token_times)
        result.itl_mean_ms = mean
        result.itl_p95_ms = p95

    async def _closed_segment(self, segment: Segment, trial_id: str, phase: str, duration_s: float) -> None:
        deadline = time.perf_counter() + duration_s
        counter = {"value": 0}
        stop = asyncio.Event()

        async def worker(worker_index: int) -> None:
            while not stop.is_set() and time.perf_counter() < deadline:
                counter["value"] += 1
                index = counter["value"]
                result = await self._request(
                    segment,
                    trial_id,
                    phase,
                    f"w{worker_index}",
                    index,
                    self.seed + index,
                )
                if result.status != "ok":
                    await asyncio.sleep(0.05)

        tasks = [asyncio.create_task(worker(i)) for i in range(max(1, segment.concurrency or 1))]
        try:
            await asyncio.wait(tasks, timeout=duration_s + 10.0)
        finally:
            stop.set()
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)

    async def _open_segment(self, segment: Segment, trial_id: str, phase: str, duration_s: float) -> None:
        rate = max(0.0, segment.arrival_rate or 0.0)
        if rate <= 0:
            await asyncio.sleep(duration_s)
            return
        deadline = time.perf_counter() + duration_s
        rng = random.Random(self.seed + int(rate * 1000))
        tasks: set[asyncio.Task] = set()
        index = 0
        while time.perf_counter() < deadline:
            index += 1
            task = asyncio.create_task(
                self._request(segment, trial_id, phase, "arrival", index, self.seed + index)
            )
            tasks.add(task)
            task.add_done_callback(tasks.discard)
            delay = rng.expovariate(rate)
            remaining = deadline - time.perf_counter()
            if remaining <= 0:
                break
            await asyncio.sleep(min(delay, remaining))
        if tasks:
            await asyncio.wait(tasks, timeout=10.0)
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)

    async def run_segment(self, segment: Segment, trial_id: str, phase: str, duration_s: float | None = None) -> None:
        from dataclasses import replace
        selected = segment if duration_s is None else replace(segment, duration_s=duration_s)
        await self.run_schedule([selected], trial_id, phase)

    async def run_schedule(self, segments: list[Segment], trial_id: str, phase: str,
                           *, deadline: float | None = None, drain_s: float = 30.0,
                           on_transition=None) -> dict[str, Any]:
        """Apply a continuous admission schedule; never drain between segments."""
        if not segments or any(s.duration_s <= 0 for s in segments):
            raise ValueError("schedule must contain positive-duration segments")
        for segment in segments:
            if segment.mode not in {"idle", "closed", "open"}:
                raise ValueError(f"unsupported schedule mode: {segment.mode}")
            if segment.mode == "closed" and not 1 <= (segment.concurrency or 1) <= 64:
                raise ValueError("concurrency must be between 1 and 64")
            if segment.mode == "open" and (segment.arrival_rate or 0) < 0:
                raise ValueError("arrival rate must be nonnegative")
        started = time.perf_counter()
        scheduled = started
        pending: set[asyncio.Task] = set()
        windows = []
        rng = random.Random(self.seed)

        def done(task):
            pending.discard(task)
            if not task.cancelled() and task.exception():
                self.warnings.append(repr(task.exception()))

        def launch(segment):
            self._request_index += 1
            task = asyncio.create_task(self._request(
                segment, trial_id, phase, f"w{self._request_index % 64}",
                self._request_index, self.seed + self._request_index))
            pending.add(task)
            task.add_done_callback(done)

        try:
            for segment in segments:
                actual = time.perf_counter()
                if deadline is not None and actual >= deadline:
                    break
                stop = scheduled + segment.duration_s
                if deadline is not None:
                    stop = min(stop, deadline)
                window = {"label": segment.label, "start_perf": actual,
                          "scheduled_start_perf": scheduled, "end_perf": stop}
                if windows:
                    windows[-1]["end_perf"] = actual
                windows.append(window)
                control = {"trial_id": trial_id, "phase": phase,
                           "model_label": self.model_label, "segment_label": segment.label,
                           "ts_perf": actual, "ts_unix": time.time(),
                           "scheduled_perf": scheduled, "lateness_ms": 1000 * (actual - scheduled),
                           "mode": segment.mode, "concurrency": segment.concurrency,
                           "arrival_rate": segment.arrival_rate, "prompt_tokens": segment.prompt_tokens,
                           "max_tokens": segment.max_tokens, "temperature": segment.temperature,
                           "in_flight": self.in_flight}
                self.controls.append(control)
                self.event("control", trial_id, phase, segment.label)
                if on_transition:
                    on_transition(segment, actual)
                next_arrival = actual
                while time.perf_counter() < stop:
                    now = time.perf_counter()
                    if segment.mode == "closed":
                        while len(pending) < min(64, segment.concurrency or 1):
                            launch(segment)
                    elif segment.mode == "open" and (segment.arrival_rate or 0) > 0:
                        while next_arrival <= now and next_arrival < stop:
                            admitted = len(pending) < 64
                            self.event("arrival" if admitted else "dropped_arrival", trial_id,
                                       phase, segment.label, scheduled_perf=next_arrival)
                            if admitted:
                                launch(segment)
                            next_arrival += rng.expovariate(segment.arrival_rate)
                    await asyncio.sleep(min(0.01, max(0, stop - time.perf_counter())))
                scheduled += segment.duration_s
            ended = time.perf_counter()
            if windows:
                windows[-1]["end_perf"] = ended
            else:
                ended = started
            self.event("admission_stop", trial_id, phase, windows[-1]["label"] if windows else "")
        finally:
            if pending:
                _, unfinished = await asyncio.wait(pending, timeout=drain_s)
                for task in unfinished:
                    task.cancel()
                await asyncio.gather(*list(pending), return_exceptions=True)
        return {"start_perf": started, "end_perf": ended, "segments": windows,
                "drain_end_perf": time.perf_counter()}
