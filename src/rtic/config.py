from __future__ import annotations

import os
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml


@dataclass(frozen=True)
class ModelSpec:
    label: str
    model_id: str
    architecture: str
    quantization: str
    tokenizer_id: str
    from_uqff: str | None = None
    max_model_len_options: tuple[int, ...] = (2048, 4096, 8192)
    notes: str = ""


@dataclass(frozen=True)
class EngineConfig:
    engine_id: str
    model: ModelSpec
    max_model_len: int | None
    max_seqs: int
    max_num_batched_tokens: int
    max_prefill_chunk_tokens: int
    prefix_cache_n: int
    paged_attn: str
    gpu_memory_utilization: float | None
    kv_cache: str | None = None
    extra_args: tuple[str, ...] = ()


@dataclass(frozen=True)
class Segment:
    label: str
    mode: str
    duration_s: float
    prompt_tokens: int
    max_tokens: int
    temperature: float
    concurrency: int | None = None
    arrival_rate: float | None = None


@dataclass(frozen=True)
class Trial:
    trial_id: str
    engine_id: str
    model_label: str
    segments: tuple[Segment, ...]
    warmup_s: float
    factors: dict[str, Any] = field(default_factory=dict)
    rep: int = 1


@dataclass(frozen=True)
class ServerConfig:
    binary: str = "mistralrs"
    host: str = "127.0.0.1"
    port: int = 0
    startup_timeout_s: float = 900.0
    stop_timeout_s: float = 30.0


@dataclass(frozen=True)
class TelemetryConfig:
    rate_hz: float = 20.0
    smi_fallback_hz: float = 2.0
    serial_port: str | None = None
    serial_baud: int = 115200
    serial_pattern: str = r"(?P<power>[-+0-9.]+)"
    system_rate_hz: float = 1.0
    device_index: int = 0


@dataclass(frozen=True)
class MetricsConfig:
    rate_hz: float = 5.0


@dataclass(frozen=True)
class Protocol:
    warmup_s: float = 20.0
    duration_s: float = 120.0
    cooldown_s: float = 300.0
    repeats: int = 3
    baseline_s: float = 10.0
    idle_stable_power_w: float = 2.0
    idle_stable_temp_c: float = 1.0


@dataclass(frozen=True)
class RunConfig:
    name: str
    seed: int
    output_root: Path
    models: dict[str, ModelSpec]
    engines: tuple[EngineConfig, ...]
    server: ServerConfig
    telemetry: TelemetryConfig
    metrics: MetricsConfig
    protocol: Protocol
    design: dict[str, Any]
    raw: dict[str, Any]


def _resolve_path(value: str | None, base: Path) -> str | None:
    if value is None:
        return None
    if value.startswith(("~", "/")):
        return str(Path(value).expanduser())
    candidate = base / value
    if candidate.exists():
        return str(candidate.resolve())
    return value


def load_models(path: str | Path, base: Path | None = None) -> dict[str, ModelSpec]:
    path = Path(path)
    base = base or path.parent
    raw = yaml.safe_load(path.read_text()) or {}
    models: dict[str, ModelSpec] = {}
    for label, entry in raw.get("models", {}).items():
        if not isinstance(entry, dict):
            raise ValueError(f"model {label!r} must be a mapping")
        model_id = _resolve_path(entry.get("model_id"), base)
        if not model_id:
            raise ValueError(f"model {label!r} needs model_id")
        tokenizer_id = entry.get("tokenizer_id") or model_id
        models[label] = ModelSpec(
            label=label,
            model_id=model_id,
            architecture=str(entry.get("architecture", "unknown")),
            quantization=str(entry.get("quantization", "unknown")),
            tokenizer_id=str(tokenizer_id),
            from_uqff=entry.get("from_uqff"),
            max_model_len_options=tuple(int(v) for v in entry.get("max_model_len_options", (2048, 4096, 8192))),
            notes=str(entry.get("notes", "")),
        )
    return models


def _engine_configs(raw: dict[str, Any], models: dict[str, ModelSpec]) -> tuple[EngineConfig, ...]:
    defaults = dict(raw.get("engine_defaults") or {})
    entries = raw.get("engines")
    if not entries:
        labels = raw.get("models") or list(models)
        entries = [{"model": label} for label in labels]
    result: list[EngineConfig] = []
    for index, entry in enumerate(entries):
        model_label = entry.get("model")
        if model_label not in models:
            raise ValueError(f"engine references unknown model {model_label!r}")
        model = models[model_label]
        get = lambda key, default=None: entry.get(key, defaults.get(key, default))
        raw_len = get("max_model_len", model.max_model_len_options[0])
        max_model_len = None if raw_len in (None, 0, "native") else int(raw_len)
        result.append(
            EngineConfig(
                engine_id=f"engine_{index:03d}",
                model=model,
                max_model_len=max_model_len,
                max_seqs=int(get("max_seqs", 32)),
                max_num_batched_tokens=int(get("max_num_batched_tokens", 4096)),
                max_prefill_chunk_tokens=int(get("max_prefill_chunk_tokens", 512)),
                prefix_cache_n=int(get("prefix_cache_n", 16)),
                paged_attn=str(get("paged_attn", "auto")),
                gpu_memory_utilization=(
                    None if get("gpu_memory_utilization") is None else float(get("gpu_memory_utilization"))
                ),
                kv_cache=get("kv_cache"),
                extra_args=tuple(str(v) for v in (entry.get("extra_args") or defaults.get("extra_args") or ())),
            )
        )
    return tuple(result)


def load_run_config(path: str | Path) -> RunConfig:
    path = Path(path).resolve()
    base = path.parent
    raw = yaml.safe_load(path.read_text()) or {}
    run = raw.get("run") or {}
    models_path = run.get("models_file") or "models.yaml"
    models = load_models(_resolve_path(str(models_path), base) if not Path(models_path).is_absolute() else models_path, base)
    server = ServerConfig(**(raw.get("server") or {}))
    telemetry = TelemetryConfig(**(raw.get("telemetry") or {}))
    metrics = MetricsConfig(**(raw.get("metrics") or {}))
    protocol = Protocol(**(raw.get("protocol") or {}))
    output_root = Path(run.get("output_root") or "data/runs")
    if not output_root.is_absolute():
        output_root = (base / output_root).resolve()
    return RunConfig(
        name=str(run.get("name") or path.stem),
        seed=int(run.get("seed", 0)),
        output_root=output_root,
        models=models,
        engines=_engine_configs(raw, models),
        server=server,
        telemetry=telemetry,
        metrics=metrics,
        protocol=protocol,
        design=dict(raw.get("design") or {}),
        raw=raw,
    )


def default_run_dir(cfg: RunConfig, run_id: str) -> Path:
    return cfg.output_root / run_id


def env_snapshot() -> dict[str, Any]:
    return {
        "cwd": os.getcwd(),
        "python": sys.version,
        "pid": os.getpid(),
    }
