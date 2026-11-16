from __future__ import annotations

import asyncio
import json
import random
import time
from dataclasses import dataclass, field
from typing import Any

import httpx
from tokenizers import Tokenizer

from .config import Segment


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
        self.tokenizer = Tokenizer.from_pretrained(tokenizer_id)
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


def _itl_stats(times: list[float]) -> tuple[float | None, float | None]:
    if len(times) < 2:
        return None, None
    gaps = [(b - a) * 1000.0 for a, b in zip(times, times[1:])]
    gaps_sorted = sorted(gaps)
    mean = sum(gaps) / len(gaps)
    index = min(len(gaps_sorted) - 1, int(round(0.95 * (len(gaps_sorted) - 1))))
    return mean, gaps_sorted[index]


class WorkloadRunner:
    def __init__(self, url: str, model_label: str, prompt_factory: PromptFactory, seed: int = 0) -> None:
        self.url = url.rstrip("/")
        self.model_label = model_label
        self.prompt_factory = prompt_factory
        self.seed = seed
        self.results: list[RequestResult] = []
        self.warnings: list[str] = []
        self._client = httpx.AsyncClient(
            timeout=httpx.Timeout(900.0, connect=10.0),
            limits=httpx.Limits(max_connections=128, max_keepalive_connections=64),
        )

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
    ) -> RequestResult:
        prompt = self.prompt_factory.prompt(segment.prompt_tokens, self.seed + request_index)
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
        )
        body = {
            "model": "default",
            "prompt": prompt,
            "max_tokens": segment.max_tokens,
            "temperature": segment.temperature,
            "top_p": 1.0,
            "top_k": 40,
            "seed": seed,
            "ignore_eos": True,
            "stream": True,
        }
        result.start_perf = time.perf_counter()
        try:
            await self._stream(body, result)
        except httpx.HTTPStatusError as exc:
            if exc.response.status_code == 400 and result.body_mode == "full":
                result.body_mode = "minimal"
                minimal = {
                    "model": "default",
                    "prompt": prompt,
                    "max_tokens": segment.max_tokens,
                    "temperature": segment.temperature,
                    "ignore_eos": True,
                    "stream": True,
                }
                result.start_perf = time.perf_counter()
                try:
                    await self._stream(minimal, result)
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
        except Exception as exc:
            result.status = "error"
            result.error = repr(exc)
        finally:
            result.end_perf = time.perf_counter()
            result.latency_s = result.end_perf - result.start_perf
            if result.first_token_perf is not None:
                result.ttft_s = result.first_token_perf - result.start_perf
            if result.completion_tokens is None:
                result.completion_tokens = result.completion_chunks
            if result.tokens_per_s is None and result.completion_tokens and result.latency_s:
                result.tokens_per_s = result.completion_tokens / result.latency_s
            self.results.append(result)
        return result

    async def _stream(self, body: dict[str, Any], result: RequestResult) -> None:
        token_times: list[float] = []
        usage: dict[str, Any] | None = None
        async with self._client.stream("POST", f"{self.url}/v1/completions", json=body) as response:
            response.raise_for_status()
            content_type = response.headers.get("content-type", "")
            if "text/event-stream" not in content_type:
                payload = await response.aread()
                data = json.loads(payload)
                choice = (data.get("choices") or [{}])[0]
                text = choice.get("text", "")
                result.completion_chunks = 1 if text else 0
                usage = data.get("usage")
                result.first_token_perf = time.perf_counter()
                token_times.append(result.first_token_perf)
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
                    text = choice.get("text")
                    if text is None:
                        delta = choice.get("delta") or {}
                        text = delta.get("content")
                    if text:
                        now = time.perf_counter()
                        if result.first_token_perf is None:
                            result.first_token_perf = now
                        token_times.append(now)
        result.completion_chunks = len(token_times)
        if usage:
            result.usage = usage
            if usage.get("prompt_tokens") is not None:
                result.prompt_tokens = int(usage["prompt_tokens"])
            if usage.get("completion_tokens") is not None:
                result.completion_tokens = int(usage["completion_tokens"])
        else:
            result.completion_tokens = result.completion_chunks
            result.prompt_tokens = self.prompt_factory.count(body["prompt"])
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
        duration = segment.duration_s if duration_s is None else duration_s
        if segment.mode == "idle":
            await asyncio.sleep(duration)
        elif segment.mode == "open":
            await self._open_segment(segment, trial_id, phase, duration)
        else:
            await self._closed_segment(segment, trial_id, phase, duration)
