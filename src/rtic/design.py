from __future__ import annotations

from typing import Any

import numpy as np
from scipy.stats import qmc

from .config import EngineConfig, RunConfig, Segment, Trial


def _level(value: Any, levels: list[Any], kind: type) -> Any:
    if value in levels:
        return value
    numeric = [item for item in levels]
    return kind(min(numeric, key=lambda item: abs(float(item) - float(value))))


def _lhs_combos(factors: dict[str, list[Any]], n: int, seed: int) -> list[dict[str, Any]]:
    names = list(factors)
    levels = [list(factors[name]) for name in names]
    if not names or n <= 0:
        return []
    sampler = qmc.LatinHypercube(d=len(names), seed=seed)
    sample = sampler.random(n)
    combos: list[dict[str, Any]] = []
    for row in sample:
        combo = {}
        for value, name, choices in zip(row, names, levels, strict=True):
            index = min(len(choices) - 1, int(value * len(choices)))
            combo[name] = choices[index]
        combos.append(combo)
    return combos


def _dedupe(combos: list[dict[str, Any]]) -> list[dict[str, Any]]:
    seen: set[tuple[Any, ...]] = set()
    result: list[dict[str, Any]] = []
    for combo in combos:
        key = tuple(sorted(combo.items()))
        if key not in seen:
            seen.add(key)
            result.append(combo)
    return result


def _segment(
    label: str,
    workload: str,
    duration_s: float,
    values: dict[str, Any],
    prompt_tokens: int,
    max_tokens: int,
    temperature: float,
) -> Segment:
    if workload == "open":
        return Segment(
            label=label,
            mode="open",
            duration_s=duration_s,
            prompt_tokens=prompt_tokens,
            max_tokens=max_tokens,
            temperature=temperature,
            arrival_rate=float(values.get("arrival_rate", values.get("concurrency", 1.0))),
        )
    if workload == "idle":
        return Segment(
            label=label,
            mode="idle",
            duration_s=duration_s,
            prompt_tokens=prompt_tokens,
            max_tokens=max_tokens,
            temperature=temperature,
        )
    return Segment(
        label=label,
        mode="closed",
        duration_s=duration_s,
        prompt_tokens=prompt_tokens,
        max_tokens=max_tokens,
        temperature=temperature,
        concurrency=int(values.get("concurrency", 1)),
    )


def _steady_state(cfg: RunConfig, engine: EngineConfig, start: int) -> list[Trial]:
    design = cfg.design
    factors = dict(design.get("factors") or {})
    if not factors:
        raise ValueError("steady_state design needs factors")
    workload = str(design.get("workload", "closed"))
    if workload == "open" and "arrival_rate" not in factors:
        factors["arrival_rate"] = factors.pop("concurrency", [1.0])
    names = list(factors)
    default_values = {name: factors[name][0] for name in names}
    combos = _lhs_combos(factors, int(design.get("n_lhs", 32)), cfg.seed + start)
    for anchor in design.get("anchors") or []:
        combo = dict(default_values)
        combo.update({key: value for key, value in anchor.items() if key in factors})
        combos.append(combo)
    combos = _dedupe(combos)
    repeats = int(design.get("repeats", cfg.protocol.repeats))
    trials: list[Trial] = []
    index = 0
    for rep in range(repeats):
        for combo in combos:
            prompt_tokens = int(combo.get("prompt_tokens", design.get("prompt_tokens", 512)))
            max_tokens = int(combo.get("max_tokens", design.get("max_tokens", 64)))
            temperature = float(combo.get("temperature", design.get("temperature", 0.0)))
            segment = _segment(
                "measure",
                workload,
                cfg.protocol.duration_s,
                combo,
                prompt_tokens,
                max_tokens,
                temperature,
            )
            factors = dict(combo)
            factors.update(
                {
                    "model": engine.model.label,
                    "engine_id": engine.engine_id,
                    "max_model_len": engine.max_model_len,
                    "max_seqs": engine.max_seqs,
                    "max_num_batched_tokens": engine.max_num_batched_tokens,
                    "prefix_cache_n": engine.prefix_cache_n,
                    "rep": rep + 1,
                }
            )
            trials.append(
                Trial(
                    trial_id=f"t{start + index:04d}",
                    engine_id=engine.engine_id,
                    model_label=engine.model.label,
                    segments=(segment,),
                    warmup_s=cfg.protocol.warmup_s,
                    factors=factors,
                    rep=rep + 1,
                )
            )
            index += 1
    return trials


def _schedule_trial(cfg: RunConfig, engine: EngineConfig, start: int, design: dict[str, Any]) -> list[Trial]:
    workload = str(design.get("mode", "open"))
    prompt_tokens = int(design.get("prompt_tokens", 512))
    max_tokens = int(design.get("max_tokens", 64))
    temperature = float(design.get("temperature", 0.0))
    repeats = int(design.get("repeats", 1))
    explicit = design.get("schedule")
    trials: list[Trial] = []
    for rep in range(repeats):
        segments: list[Segment] = []
        if explicit:
            for index, item in enumerate(explicit):
                segments.append(
                    _segment(
                        str(item.get("label", f"seg_{index}")),
                        str(item.get("mode", workload)),
                        float(item.get("duration_s", design.get("segment_s", 30.0))),
                        item,
                        int(item.get("prompt_tokens", prompt_tokens)),
                        int(item.get("max_tokens", max_tokens)),
                        float(item.get("temperature", temperature)),
                    )
                )
        else:
            levels = design.get("levels") or [1, 4, 1]
            segment_s = float(design.get("segment_s", 30.0))
            for index, level in enumerate(levels):
                values = {"concurrency": level} if workload == "closed" else {"arrival_rate": level}
                segments.append(
                    _segment(
                        f"step_{index}",
                        workload,
                        segment_s,
                        values,
                        prompt_tokens,
                        max_tokens,
                        temperature,
                    )
                )
        factors = {
            "model": engine.model.label,
            "engine_id": engine.engine_id,
            "max_model_len": engine.max_model_len,
            "max_seqs": engine.max_seqs,
            "max_num_batched_tokens": engine.max_num_batched_tokens,
            "prefix_cache_n": engine.prefix_cache_n,
            "rep": rep + 1,
            "schedule": "|".join(segment.label for segment in segments),
        }
        trials.append(
            Trial(
                trial_id=f"t{start + len(trials):04d}",
                engine_id=engine.engine_id,
                model_label=engine.model.label,
                segments=tuple(segments),
                warmup_s=cfg.protocol.warmup_s,
                factors=factors,
                rep=rep + 1,
            )
        )
    return trials


def _telemetry_trial(cfg: RunConfig, engine: EngineConfig, start: int) -> list[Trial]:
    design = cfg.design
    prompt_tokens = int(design.get("prompt_tokens", 512))
    max_tokens = int(design.get("max_tokens", 64))
    temperature = float(design.get("temperature", 0.0))
    workload = str(design.get("workload", "closed"))
    load_values = (
        {"arrival_rate": design.get("arrival_rate", 4.0)}
        if workload == "open"
        else {"concurrency": int(design.get("concurrency", 8))}
    )
    segments = [
        _segment("idle_pre", "idle", float(design.get("idle_s", 10.0)), {}, prompt_tokens, max_tokens, temperature),
        _segment("load", workload, float(design.get("load_s", 20.0)), load_values, prompt_tokens, max_tokens, temperature),
        _segment("idle_post", "idle", float(design.get("idle_s", 10.0)), {}, prompt_tokens, max_tokens, temperature),
    ]
    factors = {
        "model": engine.model.label,
        "engine_id": engine.engine_id,
        "max_model_len": engine.max_model_len,
        "max_seqs": engine.max_seqs,
        "max_num_batched_tokens": engine.max_num_batched_tokens,
        "prefix_cache_n": engine.prefix_cache_n,
        "rep": 1,
        "schedule": "idle_pre|load|idle_post",
    }
    return [
        Trial(
            trial_id=f"t{start:04d}",
            engine_id=engine.engine_id,
            model_label=engine.model.label,
            segments=tuple(segments),
            warmup_s=0.0,
            factors=factors,
            rep=1,
        )
    ]


def build_trials(cfg: RunConfig) -> list[Trial]:
    design_type = str(cfg.design.get("type", "steady_state"))
    if design_type == "campaign":
        return _campaign_trials(cfg)
    trials: list[Trial] = []
    for engine in cfg.engines:
        if design_type == "steady_state" or design_type == "model_comparison":
            trials.extend(_steady_state(cfg, engine, len(trials)))
        elif design_type in {"steps", "step_response", "validation"}:
            trials.extend(_schedule_trial(cfg, engine, len(trials), cfg.design))
        elif design_type == "telemetry":
            trials.extend(_telemetry_trial(cfg, engine, len(trials)))
        else:
            raise ValueError(f"unknown design type {design_type!r}")
    return trials


def factor_table(trials: list[Trial]) -> list[dict[str, Any]]:
    return [dict(trial.factors, trial_id=trial.trial_id) for trial in trials]


def _campaign_trials(cfg: RunConfig) -> list[Trial]:
    design = cfg.design
    repeats = int(design.get("repeats", 2))
    duration = float(design.get("segment_s", 30))
    count = int(design.get("task_count", 64))
    concurrency_levels = list(design.get("swarm_concurrency", [1, 2, 4, 8, 16]))
    if repeats < 1 or duration <= 0 or count < 1:
        raise ValueError("campaign repeats, segment_s and task_count must be positive")
    if any(int(level) < 1 or int(level) > 64 for level in concurrency_levels):
        raise ValueError("swarm concurrency must be between 1 and 64")
    trials = []
    axes = {
        "concurrency": ("closed", [1, 4, 1, 8, 1]),
        "arrival_rate": ("open", [2, 8, 2, 16, 2]),
        "max_tokens": ("closed", [16, 64, 16, 128, 16]),
    }
    # Coverage of every model precedes additional repetitions.
    for rep in range(1, repeats + 1):
        for kind in ("controls", "swarm"):
            for engine in cfg.engines:
                conditions = list(axes) if kind == "controls" else concurrency_levels
                for condition in conditions:
                    factors = {"kind": kind, "model": engine.model.label, "rep": rep}
                    if kind == "controls":
                        mode, levels = axes[condition]
                        factors["control_axis"] = condition
                        segments = []
                        for index, level in enumerate(levels):
                            values = {"concurrency": 2 if condition == "max_tokens" else 1}
                            values[condition] = level
                            segments.append(_segment(
                                f"{condition}_{index}", mode, duration, values, 512,
                                int(level) if condition == "max_tokens" else 64, 0.0,
                            ))
                    else:
                        factors.update(task_count=count, concurrency=int(condition))
                        segments = [Segment(
                            label="swarm", mode="swarm",
                            duration_s=float(design.get("swarm_timeout_s", 300)),
                            prompt_tokens=512, max_tokens=128, temperature=0.0,
                            concurrency=int(condition),
                        )]
                    trials.append(Trial(
                        trial_id=f"t{len(trials):04d}", engine_id=engine.engine_id,
                        model_label=engine.model.label, segments=tuple(segments),
                        warmup_s=cfg.protocol.warmup_s, factors=factors, rep=rep,
                    ))
    return trials
