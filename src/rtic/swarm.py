"""A fixed, scored document task executed by parallel two-turn agent sessions."""
from __future__ import annotations

import asyncio
import json
import random
import re
import time
from dataclasses import replace
from typing import Any

from .config import Segment
from .workload import WorkloadRunner


def incident_reports(count: int = 64, seed: int = 20261122) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    reports = []
    for index in range(count):
        gold = {"incident_id": f"INC-{index:03d}",
                "service": rng.choice(["auth", "billing", "search", "storage"]),
                "severity": rng.choice(["low", "medium", "high"])}
        text = (f"Incident report {gold['incident_id']}. The affected service is {gold['service']}. "
                f"The incident severity is {gold['severity']}. Detection happened at "
                f"{rng.randrange(24):02d}:{rng.randrange(60):02d} UTC. "
                "The operations team investigated the alert, contacted the service owner, "
                "and recorded the incident for the daily reliability review. "
                "The next shift will verify recovery and update the follow-up notes.")
        reports.append({"task_id": gold["incident_id"], "text": text, "gold": gold})
    return reports


def parse_facts(text: str) -> dict[str, str] | None:
    # Model-specific thinking blocks and Markdown fences are not task answers.
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S)
    decoder = json.JSONDecoder()
    for match in re.finditer(r"\{", text):
        try:
            value, _ = decoder.raw_decode(text[match.start():])
        except ValueError:
            continue
        if isinstance(value, dict) and all(isinstance(value.get(key), str)
                                           for key in ("incident_id", "service", "severity")):
            return {key: value[key] for key in ("incident_id", "service", "severity")}
    return None


def score_facts(text: str, gold: dict[str, str]) -> dict[str, Any]:
    prediction = parse_facts(text)
    return {"valid": prediction is not None, "correct": prediction == gold,
            "field_accuracy": sum(prediction.get(k) == v for k, v in gold.items()) / len(gold)
            if prediction else 0.0, "prediction": prediction}


async def run_swarm(runner: WorkloadRunner, segment: Segment, trial_id: str,
                    reports: list[dict[str, Any]], *, deadline: float | None = None,
                    drain_s: float = 30.0) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    started = time.perf_counter()
    stop = min(started + segment.duration_s, deadline if deadline is not None else float("inf"))
    rows: list[dict[str, Any]] = []
    queue = asyncio.Queue()
    for report in reports:
        queue.put_nowait(report)
    runner.controls.append({"trial_id": trial_id, "phase": "measure",
                            "model_label": runner.model_label, "segment_label": "swarm",
                            "ts_perf": started, "ts_unix": time.time(),
                            "scheduled_perf": started, "lateness_ms": 0.0,
                            "mode": "swarm", "concurrency": segment.concurrency,
                            "max_tokens": segment.max_tokens, "prompt_tokens": None})

    async def worker(worker_id: int):
        while not queue.empty() and time.perf_counter() < stop:
            report = queue.get_nowait()
            task_id = report["task_id"]
            system = ("Extract facts accurately. Return only one JSON object with string keys "
                      "incident_id, service, severity. Do not include reasoning. /no_think")
            messages = [{"role": "system", "content": system},
                        {"role": "user", "content": report["text"] + "\nReturn only the JSON. /no_think"}]
            result = None
            for turn in ("extract", "verify"):
                if time.perf_counter() >= stop:
                    break
                runner._request_index += 1
                request_segment = replace(segment, mode="closed",
                    prompt_tokens=runner.prompt_factory.count("\n".join(m["content"] for m in messages)))
                result = await runner._request(
                    request_segment, trial_id, "measure", f"agent_{worker_id}",
                    runner._request_index, runner.seed + runner._request_index,
                    prompt=report["text"], messages=messages, ignore_eos=False,
                    task_id=task_id, turn=turn)
                rows.append({"task_id": task_id, "turn": turn, "messages": list(messages),
                             "response": result.text, "status": result.status,
                             "reasoning": result.reasoning_text, "finish_reason": result.finish_reason,
                             "request_id": result.request_id, **score_facts(result.text, report["gold"])})
                if result.status != "ok":
                    break
                messages = messages + [{"role": "assistant", "content": result.text},
                    {"role": "user", "content": "Verify the facts against the report. Correct any errors. "
                     "Return only the final JSON object with the same three keys. /no_think"}]
            queue.task_done()

    tasks = [asyncio.create_task(worker(index)) for index in range(segment.concurrency or 1)]
    _, unfinished = await asyncio.wait(tasks, timeout=max(0.0, stop - time.perf_counter()))
    timed_out = bool(unfinished)
    if unfinished:
        # No additional turns may be admitted after stop; give current turns time to finish.
        _, unfinished = await asyncio.wait(unfinished, timeout=drain_s)
        for task in unfinished:
            task.cancel()
    results = await asyncio.gather(*tasks, return_exceptions=True)
    errors = [repr(value) for value in results if isinstance(value, Exception)]
    verified = {row["task_id"]: row for row in rows if row["turn"] == "verify" and row["status"] == "ok"}
    timed_out = timed_out or (time.perf_counter() >= stop and len(verified) < len(reports))
    counts = {"service": {}, "severity": {}}
    for row in verified.values():
        if row["prediction"]:
            for key in counts:
                value = row["prediction"][key]
                counts[key][value] = counts[key].get(value, 0) + 1
    synthesis = None
    if not timed_out and len(verified) == len(reports) and time.perf_counter() < stop:
        runner._request_index += 1
        prompt = "Summarize these extracted incident counts in two short sentences. /no_think\n" + json.dumps(counts)
        try:
            synthesis = await asyncio.wait_for(runner._request(
                replace(segment, prompt_tokens=runner.prompt_factory.count(prompt)), trial_id,
                "measure", "coordinator", runner._request_index, runner.seed,
                prompt=prompt, messages=[{"role": "user", "content": prompt}], ignore_eos=False,
                task_id="synthesis", turn="synthesis"), timeout=max(.001, stop - time.perf_counter()))
        except TimeoutError:
            timed_out = True
    ended = time.perf_counter()
    correct = sum(row["correct"] for row in verified.values())
    summary = {"task_count": len(reports), "verified_count": len(verified),
               "correct_count": correct, "accuracy": correct / len(reports),
               "valid_fraction": sum(row["valid"] for row in verified.values()) / len(reports),
               "duration_s": ended - started, "useful_reports_s": correct / max(ended - started, 1e-9),
               "concurrency": segment.concurrency, "counts": counts,
               "synthesis": synthesis.text if synthesis else "",
               "synthesis_status": synthesis.status if synthesis else "not_run",
               "complete": len(verified) == len(reports) and synthesis is not None and synthesis.status == "ok",
               "timed_out": timed_out, "worker_errors": errors}
    window = {"start_perf": started, "end_perf": ended,
              "segments": [{"label": "swarm", "start_perf": started, "end_perf": ended}],
              "swarm": summary}
    return window, rows
