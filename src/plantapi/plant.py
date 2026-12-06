"""Plant API: one interface to spawn an inference engine, actuate it, and measure it.

`InferencePlant` owns everything that touches the engine process or the GPUs:
lifecycle (`serve`/`close`), runtime actuation (`update`), and telemetry
(`measure`/`set_context`/`drain`). Experiments and controllers should talk only
to this API, never to the engine or NVML directly.

The backend is pluggable through the internal `EngineBackend` protocol. The
default (and currently only) backend is mistralrs; a vLLM backend (e.g.
shared-memory scheduler control) can be added without changing code that uses
`InferencePlant`.
"""

from __future__ import annotations

import os
import signal
import socket
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

import httpx
import pynvml

from .collector import Collector, _call


@dataclass(frozen=True)
class PlantConfig:
    """Everything needed to bring up a plant. No machine-specific defaults."""

    model_id: str
    engine: str = "mistralrs"
    binary: str = "mistralrs"
    host: str = "127.0.0.1"
    port: int = 0  # 0 = pick a free port
    gpu_ids: tuple[int, ...] = (0,)
    max_seqs: int = 32
    max_model_len: int | None = None
    max_num_batched_tokens: int = 4096
    max_prefill_chunk_tokens: int = 512
    prefix_cache_n: int = 0
    paged_attn: str = "auto"
    kv_cache: str | None = None
    gpu_memory_utilization: float | None = None
    from_uqff: str | None = None
    extra_args: tuple[str, ...] = ()
    startup_timeout_s: float = 900.0
    telemetry_hz: float = 20.0
    metrics_hz: float = 5.0
    log_path: str | Path = "plant_server.log"
    gguf_path: Path | None = None
    tokenizer_path: Path | None = None


@dataclass(frozen=True)
class PlantAction:
    """Actuation knobs. Hardware knobs are applied via NVML by every backend.

    Scheduler knobs require an engine with a runtime control interface (e.g.
    vLLM via shared memory); backends without one report them as unapplied.
    """

    power_limit_w: float | None = None
    gpu_clock_mhz: tuple[int, int] | None = None
    max_active_seqs: int | None = None
    spec_tokens: int | None = None
    max_scheduled_tokens: int | None = None


@dataclass(frozen=True)
class PlantState:
    """Sub-millisecond snapshot of hardware state plus engine queue depth.

    Per-request latency (TTFT/ITL) is measured client-side by the workload
    runner, not here.
    """

    timestamp_s: float
    gpu_power_inst_w: float
    gpu_power_avg_w: float  # exact average since the previous measure() via delta-E/delta-t
    gpu_temp_c: float
    gpu_sm_util_pct: float
    gpu_mem_used_mb: float
    gpu_clock_mhz: int
    requests_in_flight: float | None = None


class EngineBackend(Protocol):
    """Engine-specific process lifecycle and scheduler actuation."""

    def command(self, cfg: PlantConfig, port: int) -> list[str]: ...

    def wait_ready(
        self,
        proc: subprocess.Popen,
        url: str,
        timeout_s: float,
        log_tail: Any,
    ) -> None: ...

    def apply_scheduler(self, cfg: PlantConfig, action: PlantAction) -> dict[str, Any]:
        """Actuate scheduler knobs; returns the knobs that could not be applied."""
        ...


class MistralRSBackend:
    """Serves a model with the mistralrs binary. No runtime scheduler interface."""

    def command(self, cfg: PlantConfig, port: int) -> list[str]:
        command = [
            cfg.binary,
            "serve",
            "--max-seqs",
            str(cfg.max_seqs),
            "--max-num-batched-tokens",
            str(cfg.max_num_batched_tokens),
            "--max-prefill-chunk-tokens",
            str(cfg.max_prefill_chunk_tokens),
            "--prefix-cache-n",
            str(cfg.prefix_cache_n),
            "--paged-attn",
            cfg.paged_attn,
            "--host",
            cfg.host,
            "--port",
            str(port),
        ]
        if cfg.kv_cache:
            command += ["--kv-cache", cfg.kv_cache]
        elif cfg.gpu_memory_utilization is not None:
            command += ["--gpu-memory-utilization", str(cfg.gpu_memory_utilization)]
        if cfg.gguf_path is not None:
            if cfg.from_uqff is not None:
                raise ValueError("select either GGUF or UQFF weights")
            command += ["--format", "gguf", "--quantized-file", str(cfg.gguf_path)]
        else:
            command += ["-m", cfg.model_id]
        if cfg.tokenizer_path is not None:
            command += ["--tokenizer", str(cfg.tokenizer_path)]
        if cfg.max_model_len is not None:
            command += ["--max-model-len", str(cfg.max_model_len)]
        if cfg.from_uqff:
            command += ["--from-uqff", cfg.from_uqff]
        command += list(cfg.extra_args)
        return command

    def wait_ready(
        self,
        proc: subprocess.Popen,
        url: str,
        timeout_s: float,
        log_tail: Any,
    ) -> None:
        deadline = time.perf_counter() + timeout_s
        with httpx.Client(timeout=5.0) as client:
            while time.perf_counter() < deadline:
                if proc.poll() is not None:
                    raise RuntimeError(
                        f"mistralrs exited with code {proc.returncode}\n{log_tail()}"
                    )
                try:
                    payload = client.get(f"{url}/v1/models").json()
                    entries = payload.get("data") or []
                    if entries and str(entries[0].get("status", "loaded")) in {"loaded", "ready"}:
                        return
                except httpx.HTTPError:
                    pass
                time.sleep(1.0)
        raise RuntimeError(
            f"mistralrs did not become ready within {timeout_s}s\n{log_tail()}"
        )

    def apply_scheduler(self, cfg: PlantConfig, action: PlantAction) -> dict[str, Any]:
        return {
            key: value
            for key, value in (
                ("max_active_seqs", action.max_active_seqs),
                ("spec_tokens", action.spec_tokens),
                ("max_scheduled_tokens", action.max_scheduled_tokens),
            )
            if value is not None
        }


_BACKENDS: dict[str, type] = {"mistralrs": MistralRSBackend}


def _make_backend(name: str) -> EngineBackend:
    if name not in _BACKENDS:
        raise ValueError(f"unknown engine {name!r}; available: {sorted(_BACKENDS)}")
    return _BACKENDS[name]()


def _free_port(host: str) -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind((host, 0))
        return int(sock.getsockname()[1])


def _tail(path: Path, lines: int = 40) -> str:
    try:
        content = path.read_text(errors="replace").splitlines()
    except OSError:
        return ""
    return "\n".join(content[-lines:])


class InferencePlant:
    """Single access point for the inference engine and its GPUs."""

    def __init__(self, cfg: PlantConfig) -> None:
        self.cfg = cfg
        self.backend = _make_backend(cfg.engine)
        self.process: subprocess.Popen | None = None
        self.port: int | None = None
        self.load_seconds: float | None = None
        self.command: list[str] = []
        self._collector = Collector()
        self.errors = self._collector.errors
        pynvml.nvmlInit()
        try:
            self._handles = [pynvml.nvmlDeviceGetHandleByIndex(i) for i in cfg.gpu_ids]
        except BaseException:
            pynvml.nvmlShutdown()
            raise
        self._nvml_open = True
        self._clock_locked: set[int] = set()
        self._power_constraints_mw = [
            _call(pynvml.nvmlDeviceGetPowerManagementLimitConstraints, h) or (0, 1_000_000)
            for h in self._handles
        ]
        self._last_energy_mj = [
            _call(pynvml.nvmlDeviceGetTotalEnergyConsumption, h) for h in self._handles
        ]
        self._last_measure_ts = time.monotonic()
        self._log_file: Any = None

    @property
    def url(self) -> str:
        return f"http://{self.cfg.host}:{self.port}"

    def hardware_info(self) -> dict[str, Any]:
        """Report the driver and sampled devices for experiment provenance."""
        return {
            "driver_version": _call(pynvml.nvmlSystemGetDriverVersion),
            "gpus": [
                {"index": index, "name": _call(pynvml.nvmlDeviceGetName, handle),
                 "uuid": _call(pynvml.nvmlDeviceGetUUID, handle)}
                for index, handle in zip(self.cfg.gpu_ids, self._handles, strict=True)
            ],
        }

    def start_telemetry(self) -> None:
        """Start NVML sampling without launching an inference server."""
        if not self._nvml_open:
            raise RuntimeError("plant is closed")
        self._collector.start_nvml(self._handles, self.cfg.gpu_ids, self.cfg.telemetry_hz)

    def serve(self) -> "InferencePlant":
        """Spawn the engine subprocess, block until healthy, start telemetry."""
        try:
            self.port = self.cfg.port or _free_port(self.cfg.host)
            log_path = Path(self.cfg.log_path)
            log_path.parent.mkdir(parents=True, exist_ok=True)
            self._log_file = log_path.open("a", encoding="utf-8")
            self.command = self.backend.command(self.cfg, self.port)
            self._log_file.write(f"$ {' '.join(self.command)}\n")
            self._log_file.flush()
            started = time.perf_counter()
            self.process = subprocess.Popen(
                self.command, stdout=self._log_file, stderr=subprocess.STDOUT,
                stdin=subprocess.DEVNULL, start_new_session=True,
            )
            self.backend.wait_ready(
                self.process, self.url, self.cfg.startup_timeout_s, lambda: _tail(log_path)
            )
            self.load_seconds = time.perf_counter() - started
            self.set_context(trial_id="", phase="startup", segment_label="")
            self._collector.start(self._handles, self.cfg.gpu_ids, self.cfg.telemetry_hz,
                                  self.url, self.cfg.metrics_hz)
        except BaseException:
            self.close()
            raise
        return self

    def update(self, action: PlantAction) -> dict[str, Any]:
        """Non-blocking actuation. Returns scheduler knobs the backend could not apply."""
        for index, (handle, constraints) in enumerate(
            zip(self._handles, self._power_constraints_mw, strict=True)
        ):
            if action.power_limit_w is not None:
                lo_mw, hi_mw = constraints
                watts = max(lo_mw / 1000.0, min(float(action.power_limit_w), hi_mw / 1000.0))
                pynvml.nvmlDeviceSetPowerManagementLimit(handle, int(watts * 1000))
            if action.gpu_clock_mhz is not None:
                min_mhz, max_mhz = action.gpu_clock_mhz
                pynvml.nvmlDeviceSetGpuLockedClocks(handle, int(min_mhz), int(max_mhz))
                self._clock_locked.add(index)
        return self.backend.apply_scheduler(self.cfg, action)

    def measure(self) -> PlantState:
        """Sub-millisecond non-blocking read of hardware energy + engine queue state."""
        now = time.monotonic()
        dt = max(now - self._last_measure_ts, 1e-6)
        inst_power_w = 0.0
        avg_power_w = 0.0
        temps, utils, clocks = [], [], []
        mem_used_mb = 0.0
        for idx, handle in enumerate(self._handles):
            inst_power_w += (_call(pynvml.nvmlDeviceGetPowerUsage, handle) or 0) / 1000.0
            energy_mj = _call(pynvml.nvmlDeviceGetTotalEnergyConsumption, handle)
            last_mj = self._last_energy_mj[idx]
            if energy_mj is not None and last_mj is not None:
                avg_power_w += ((energy_mj - last_mj) / 1000.0) / dt
            self._last_energy_mj[idx] = energy_mj
            temp = _call(pynvml.nvmlDeviceGetTemperature, handle, pynvml.NVML_TEMPERATURE_GPU)
            if temp is not None:
                temps.append(float(temp))
            util = _call(pynvml.nvmlDeviceGetUtilizationRates, handle)
            if util is not None:
                utils.append(float(util.gpu))
            mem = _call(pynvml.nvmlDeviceGetMemoryInfo, handle)
            if mem is not None:
                mem_used_mb += mem.used / 1024.0**2
            clock = _call(pynvml.nvmlDeviceGetClockInfo, handle, pynvml.NVML_CLOCK_SM)
            if clock is not None:
                clocks.append(int(clock))
        self._last_measure_ts = now
        in_flight = self._collector.latest_metric("http_requests_in_flight")
        return PlantState(
            timestamp_s=time.time(),
            gpu_power_inst_w=inst_power_w,
            gpu_power_avg_w=avg_power_w if avg_power_w > 0 else inst_power_w,
            gpu_temp_c=sum(temps) / len(temps) if temps else float("nan"),
            gpu_sm_util_pct=sum(utils) / len(utils) if utils else float("nan"),
            gpu_mem_used_mb=mem_used_mb,
            gpu_clock_mhz=int(sum(clocks) / len(clocks)) if clocks else 0,
            requests_in_flight=in_flight,
        )

    def set_context(self, **labels: str) -> None:
        """Tag subsequently sampled rows, e.g. set_context(trial_id='t0', phase='measure')."""
        self._collector.set_context(**labels)

    def drain(self, *, include_diagnostics: bool = False) -> list[dict[str, Any]]:
        """Drain telemetry and metrics, with optional collector diagnostics."""
        rows = self._collector.drain()
        return rows if include_diagnostics else [row for row in rows if row["source"] != "collector"]

    def close(self) -> None:
        self._collector.close()
        if self.process is not None:
            if self.process.poll() is None:
                try:
                    os.killpg(os.getpgid(self.process.pid), signal.SIGINT)
                except Exception:
                    self.process.terminate()
                try:
                    self.process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    try:
                        os.killpg(os.getpgid(self.process.pid), signal.SIGKILL)
                    except Exception:
                        self.process.kill()
                    self.process.wait(timeout=10)
            self.process = None
        if self._log_file is not None:
            self._log_file.close()
            self._log_file = None
        for index in self._clock_locked:
            _call(pynvml.nvmlDeviceResetGpuLockedClocks, self._handles[index])
        self._clock_locked.clear()
        if self._nvml_open:
            _call(pynvml.nvmlShutdown)
            self._nvml_open = False

    def __enter__(self) -> "InferencePlant":
        return self.serve()

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()
