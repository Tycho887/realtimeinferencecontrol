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
import re
import signal
import socket
import subprocess
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

import httpx
import pynvml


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
        command += ["-m", cfg.model_id]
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


def _call(fn: Any, *args: Any) -> Any:
    try:
        return fn(*args)
    except Exception:
        return None


class _Context:
    """Labels (trial/phase/segment) attached to every sampled row."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._labels: dict[str, str] = {}
        self._phase_start = time.perf_counter()

    def set(self, **labels: str) -> None:
        with self._lock:
            self._labels = dict(labels)
            self._phase_start = time.perf_counter()

    def snapshot(self) -> tuple[dict[str, str], float]:
        with self._lock:
            return dict(self._labels), self._phase_start


class _NvmlSampler(threading.Thread):
    def __init__(self, handles: list, gpu_ids: tuple[int, ...], rate_hz: float, plant: "InferencePlant") -> None:
        super().__init__(name="nvml-sampler", daemon=True)
        self.handles = handles
        self.gpu_ids = gpu_ids
        self.rate_hz = rate_hz
        self.plant = plant
        self.stop_event = threading.Event()

    def _sample(self, gpu_id: int, handle: Any) -> dict[str, Any]:
        row: dict[str, Any] = {"source": "nvml", "gpu_id": gpu_id}
        fields = {
            "power_w": (pynvml.nvmlDeviceGetPowerUsage, 0.001),
            "power_limit_w": (pynvml.nvmlDeviceGetPowerManagementLimit, 0.001),
            "temp_gpu_c": (pynvml.nvmlDeviceGetTemperature, pynvml.NVML_TEMPERATURE_GPU),
            "clock_sm_mhz": (pynvml.nvmlDeviceGetClockInfo, pynvml.NVML_CLOCK_SM),
            "clock_mem_mhz": (pynvml.nvmlDeviceGetClockInfo, pynvml.NVML_CLOCK_MEM),
            "pstate": (pynvml.nvmlDeviceGetPerformanceState,),
            "energy_mj": (pynvml.nvmlDeviceGetTotalEnergyConsumption,),
        }
        for name, spec in fields.items():
            fn, extra = spec[0], spec[1:]
            args = (handle,) + tuple(a for a in extra if isinstance(a, int))
            scale = extra[-1] if extra and isinstance(extra[-1], float) else None
            value = _call(fn, *args)
            if value is not None:
                row[name] = float(value) * scale if scale else float(value)
        util = _call(pynvml.nvmlDeviceGetUtilizationRates, handle)
        if util is not None:
            row["util_gpu_pct"] = float(util.gpu)
            row["util_mem_pct"] = float(util.memory)
        mem = _call(pynvml.nvmlDeviceGetMemoryInfo, handle)
        if mem is not None:
            row["mem_used_mib"] = mem.used / 1024.0**2
        return row

    def run(self) -> None:
        period = 1.0 / max(self.rate_hz, 0.1)
        while not self.stop_event.is_set():
            started = time.perf_counter()
            labels, phase_start = self.plant._context.snapshot()
            rows = []
            for gpu_id, handle in zip(self.gpu_ids, self.handles, strict=True):
                row = self._sample(gpu_id, handle)
                row.update(
                    ts_perf=started,
                    ts_unix=time.time(),
                    phase_elapsed_s=started - phase_start,
                    **labels,
                )
                rows.append(row)
            self.plant._add_rows(rows)
            self.stop_event.wait(max(0.0, period - (time.perf_counter() - started)))

    def stop(self) -> None:
        self.stop_event.set()


_METRIC_LINE = re.compile(r"^(?P<name>[a-zA-Z_:][a-zA-Z0-9_:]*)(?:\{(?P<labels>[^}]*)\})?\s+(?P<value>\S+)$")
_KEEP_PREFIXES = ("mistralrs_",)
_KEEP_NAMES = {"http_requests_in_flight", "http_requests_total"}


class _MetricsSampler(threading.Thread):
    def __init__(self, base_url: str, rate_hz: float, plant: "InferencePlant") -> None:
        super().__init__(name="metrics-sampler", daemon=True)
        self.base_url = base_url.rstrip("/")
        self.rate_hz = rate_hz
        self.plant = plant
        self.stop_event = threading.Event()
        self.latest: dict[str, float] = {}
        self._client = httpx.Client(timeout=3.0)

    def _scrape(self) -> list[dict[str, Any]]:
        try:
            response = self._client.get(f"{self.base_url}/metrics")
        except httpx.HTTPError as exc:
            self.plant.errors["metrics"] = repr(exc)
            return []
        if response.status_code != 200:
            return []
        started = time.perf_counter()
        rows = []
        for line in response.text.splitlines():
            match = _METRIC_LINE.match(line.strip())
            if not match:
                continue
            name = match.group("name")
            if not (name.startswith(_KEEP_PREFIXES) or name in _KEEP_NAMES):
                continue
            try:
                value = float(match.group("value"))
            except ValueError:
                continue
            labels = match.group("labels") or ""
            if not labels:
                self.latest[name] = value
            rows.append(
                {"source": "metrics", "ts_perf": started, "name": name, "labels": labels, "value": value}
            )
        return rows

    def run(self) -> None:
        period = 1.0 / max(self.rate_hz, 0.1)
        while not self.stop_event.is_set():
            started = time.perf_counter()
            labels, phase_start = self.plant._context.snapshot()
            rows = self._scrape()
            for row in rows:
                row.update(ts_unix=time.time(), phase_elapsed_s=started - phase_start, **labels)
            self.plant._add_rows(rows)
            self.stop_event.wait(max(0.0, period - (time.perf_counter() - started)))

    def stop(self) -> None:
        self.stop_event.set()
        try:
            self._client.close()
        except Exception:
            pass


class InferencePlant:
    """Single access point for the inference engine and its GPUs."""

    def __init__(self, cfg: PlantConfig) -> None:
        self.cfg = cfg
        self.backend = _make_backend(cfg.engine)
        self.process: subprocess.Popen | None = None
        self.port: int | None = None
        self.load_seconds: float | None = None
        self.errors: dict[str, str] = {}
        pynvml.nvmlInit()
        self._handles = [pynvml.nvmlDeviceGetHandleByIndex(i) for i in cfg.gpu_ids]
        self._power_constraints_mw = [
            _call(pynvml.nvmlDeviceGetPowerManagementLimitConstraints, h) or (0, 1_000_000)
            for h in self._handles
        ]
        self._last_energy_mj = [
            _call(pynvml.nvmlDeviceGetTotalEnergyConsumption, h) for h in self._handles
        ]
        self._last_measure_ts = time.monotonic()
        self._context = _Context()
        self._buffer: list[dict[str, Any]] = []
        self._buffer_lock = threading.Lock()
        self._samplers: list[threading.Thread] = []
        self._metrics: _MetricsSampler | None = None
        self._log_file: Any = None

    @property
    def url(self) -> str:
        return f"http://{self.cfg.host}:{self.port}"

    def _add_rows(self, rows: list[dict[str, Any]]) -> None:
        if not rows:
            return
        with self._buffer_lock:
            self._buffer.extend(rows)

    def serve(self) -> "InferencePlant":
        """Spawn the engine subprocess, block until healthy, start telemetry."""
        self.port = self.cfg.port or _free_port(self.cfg.host)
        log_path = Path(self.cfg.log_path)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        self._log_file = log_path.open("a", encoding="utf-8")
        command = self.backend.command(self.cfg, self.port)
        self._log_file.write(f"$ {' '.join(command)}\n")
        self._log_file.flush()
        started = time.perf_counter()
        self.process = subprocess.Popen(
            command,
            stdout=self._log_file,
            stderr=subprocess.STDOUT,
            stdin=subprocess.DEVNULL,
            start_new_session=True,
        )
        try:
            self.backend.wait_ready(
                self.process, self.url, self.cfg.startup_timeout_s, lambda: _tail(log_path)
            )
        except Exception:
            self.close()
            raise
        self.load_seconds = time.perf_counter() - started
        self.set_context(trial_id="", phase="startup", segment_label="")
        nvml = _NvmlSampler(self._handles, self.cfg.gpu_ids, self.cfg.telemetry_hz, self)
        metrics = _MetricsSampler(self.url, self.cfg.metrics_hz, self)
        self._samplers = [nvml, metrics]
        self._metrics = metrics
        for sampler in self._samplers:
            sampler.start()
        return self

    def update(self, action: PlantAction) -> dict[str, Any]:
        """Non-blocking actuation. Returns scheduler knobs the backend could not apply."""
        for handle, constraints in zip(self._handles, self._power_constraints_mw, strict=True):
            if action.power_limit_w is not None:
                lo_mw, hi_mw = constraints
                watts = max(lo_mw / 1000.0, min(float(action.power_limit_w), hi_mw / 1000.0))
                pynvml.nvmlDeviceSetPowerManagementLimit(handle, int(watts * 1000))
            if action.gpu_clock_mhz is not None:
                min_mhz, max_mhz = action.gpu_clock_mhz
                pynvml.nvmlDeviceSetGpuLockedClocks(handle, int(min_mhz), int(max_mhz))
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
        in_flight = self._metrics.latest.get("http_requests_in_flight") if self._metrics else None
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
        self._context.set(**labels)

    def drain(self) -> list[dict[str, Any]]:
        """Return all telemetry/metrics rows buffered since the last drain."""
        with self._buffer_lock:
            rows, self._buffer = self._buffer, []
        return rows

    def close(self) -> None:
        for sampler in self._samplers:
            sampler.stop()
        for sampler in self._samplers:
            sampler.join(timeout=5.0)
        self._samplers = []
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
        for handle in self._handles:
            _call(pynvml.nvmlDeviceResetGpuLockedClocks, handle)
        _call(pynvml.nvmlShutdown)

    def __enter__(self) -> "InferencePlant":
        return self.serve()

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()
