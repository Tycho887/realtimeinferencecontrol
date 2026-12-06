"""Background NVML and Prometheus sampling for the plant API."""

from __future__ import annotations

import re
import threading
import time
from typing import Any

import httpx
import pynvml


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

    def stamp(self) -> dict[str, Any]:
        with self._lock:
            started = time.perf_counter()
            return {**self._labels, "ts_perf": started, "ts_unix": time.time(),
                    "phase_elapsed_s": started - self._phase_start}


class _NvmlSampler(threading.Thread):
    def __init__(self, handles: list, gpu_ids: tuple[int, ...], rate_hz: float, collector: "Collector") -> None:
        super().__init__(name="nvml-sampler", daemon=True)
        self.handles = handles
        self.gpu_ids = gpu_ids
        self.rate_hz = rate_hz
        self.collector = collector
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
        previous = None
        while not self.stop_event.is_set():
            stamp = self.collector.stamp()
            started = stamp["ts_perf"]
            rows = []
            if previous is not None and started - previous > 2.5 * period:
                rows.append({"source": "collector", "event": "nvml_gap",
                             "gap_s": started - previous, **stamp})
            previous = started
            for gpu_id, handle in zip(self.gpu_ids, self.handles, strict=True):
                row = self._sample(gpu_id, handle)
                rows.append({**stamp, **row})
                if "power_w" not in row:
                    rows.append({"source": "collector", "event": "missing_power",
                                 "gpu_id": gpu_id, **stamp})
            self.collector._add_rows(rows)
            self.stop_event.wait(max(0.0, period - (time.perf_counter() - started)))

    def stop(self) -> None:
        self.stop_event.set()


_METRIC_LINE = re.compile(r"^(?P<name>[a-zA-Z_:][a-zA-Z0-9_:]*)(?:\{(?P<labels>[^}]*)\})?\s+(?P<value>\S+)$")
_KEEP_PREFIXES = ("mistralrs_",)
_KEEP_NAMES = {"http_requests_in_flight", "http_requests_total"}
_COMPLETION_PATH = re.compile(r'(?:^|,\s*)path="/v1/(?:chat/)?completions"(?=,|$)')


class _MetricsSampler(threading.Thread):
    def __init__(self, base_url: str, rate_hz: float, collector: "Collector") -> None:
        super().__init__(name="metrics-sampler", daemon=True)
        self.base_url = base_url.rstrip("/")
        self.rate_hz = rate_hz
        self.collector = collector
        self.stop_event = threading.Event()
        self.latest: dict[str, float] = {}
        self._client = httpx.Client(timeout=3.0)

    def _scrape(self, stamp: dict[str, Any]) -> list[dict[str, Any]]:
        response = self._client.get(f"{self.base_url}/metrics")
        response.raise_for_status()
        rows = []
        latest = {}
        completion_gauges = []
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
                latest[name] = value
            elif name == "http_requests_in_flight":
                completion_gauges.append(value if _COMPLETION_PATH.search(labels) else 0.0)
            rows.append(
                {**stamp, "source": "metrics", "name": name, "labels": labels, "value": value}
            )
        if completion_gauges:
            latest.setdefault("http_requests_in_flight", sum(completion_gauges))
        self.latest = latest
        return rows

    def run(self) -> None:
        period = 1.0 / max(self.rate_hz, 0.1)
        previous = None
        with self._client:
            while not self.stop_event.is_set():
                stamp = self.collector.stamp()
                started = stamp["ts_perf"]
                rows = []
                if previous is not None and started - previous > 2.5 * period:
                    rows.append({"source": "collector", "event": "metrics_gap",
                                 "gap_s": started - previous, **stamp})
                previous = started
                try:
                    metrics = self._scrape(stamp)
                    if not metrics:
                        raise ValueError("no recognized metrics in scrape")
                    rows.extend(metrics)
                except (httpx.HTTPError, ValueError) as exc:
                    self.latest = {}
                    self.collector.errors["metrics"] = str(exc)
                    rows.append({"source": "collector", "event": "metrics_error",
                                 "error": str(exc), **stamp})
                self.collector._add_rows(rows)
                self.stop_event.wait(max(0.0, period - (time.perf_counter() - started)))

    def stop(self) -> None:
        self.stop_event.set()


class Collector:
    def __init__(self) -> None:
        self._context = _Context()
        self._lock = threading.Lock()
        self._buffer: list[dict[str, Any]] = []
        self._nvml: _NvmlSampler | None = None
        self._metrics: _MetricsSampler | None = None
        self.errors: dict[str, str] = {}

    def start_nvml(self, handles: list, gpu_ids: tuple[int, ...], telemetry_hz: float) -> None:
        if self._nvml is not None:
            return
        self._nvml = _NvmlSampler(handles, gpu_ids, telemetry_hz, self)
        self._nvml.start()

    def start(self, handles: list, gpu_ids: tuple[int, ...], telemetry_hz: float,
              url: str, metrics_hz: float) -> None:
        self.start_nvml(handles, gpu_ids, telemetry_hz)
        if metrics_hz > 0:
            self._metrics = _MetricsSampler(url, metrics_hz, self)
            self._metrics.start()

    def close(self) -> None:
        samplers = [sampler for sampler in (self._nvml, self._metrics) if sampler is not None]
        for sampler in samplers:
            sampler.stop()
        for sampler in samplers:
            if sampler.ident is not None:
                sampler.join(timeout=5.0)
        self._nvml = self._metrics = None

    def set_context(self, **labels: str) -> None:
        self._context.set(**labels)

    def stamp(self) -> dict[str, Any]:
        return self._context.stamp()

    def _add_rows(self, rows: list[dict[str, Any]]) -> None:
        with self._lock:
            self._buffer.extend(rows)

    def drain(self) -> list[dict[str, Any]]:
        with self._lock:
            rows, self._buffer = self._buffer, []
        return rows

    def latest_metric(self, name: str) -> float | None:
        return self._metrics.latest.get(name) if self._metrics else None


