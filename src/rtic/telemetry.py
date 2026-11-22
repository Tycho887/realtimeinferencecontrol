from __future__ import annotations

import re
import os
import subprocess
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

try:
    import pynvml
except ImportError:  # pragma: no cover - doctor reports the missing package
    pynvml = None


from .config import TelemetryConfig


THROTTLE_REASONS = {}
if pynvml is not None:
    for name in dir(pynvml):
        if name.startswith("nvmlClocksThrottleReason") and name not in {
            "nvmlClocksThrottleReasonAll",
            "nvmlClocksThrottleReasonNone",
        }:
            THROTTLE_REASONS[getattr(pynvml, name)] = name.removeprefix("nvmlClocksThrottleReason")


def decode_throttle(mask: int) -> str:
    if not mask:
        return ""
    return "|".join(reason for bit, reason in THROTTLE_REASONS.items() if mask & bit)


@dataclass
class SampleContext:
    trial_id: str = "baseline"
    phase: str = "baseline"
    engine_id: str = ""
    model_label: str = ""
    segment_label: str = ""

    def as_dict(self) -> dict[str, Any]:
        return {
            "trial_id": self.trial_id,
            "phase": self.phase,
            "engine_id": self.engine_id,
            "model_label": self.model_label,
            "segment_label": self.segment_label,
        }


class ContextBox:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._context = SampleContext()
        self._phase_start = time.perf_counter()

    def set(self, **kwargs: Any) -> None:
        with self._lock:
            self._context = SampleContext(**kwargs)
            self._phase_start = time.perf_counter()

    def snapshot(self) -> tuple[SampleContext, float]:
        with self._lock:
            return self._context, self._phase_start


class SampleBuffer:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._rows: list[dict[str, Any]] = []

    def add(self, row: dict[str, Any]) -> None:
        with self._lock:
            self._rows.append(row)

    def drain(self) -> list[dict[str, Any]]:
        with self._lock:
            rows, self._rows = self._rows, []
            return rows

    def __len__(self) -> int:
        with self._lock:
            return len(self._rows)


def _call(fn, *args):
    try:
        return fn(*args)
    except Exception:
        return None


class NvmlSampler(threading.Thread):
    def __init__(self, rate_hz: float, context: ContextBox, buffer: SampleBuffer, device_index: int = 0) -> None:
        super().__init__(name="nvml-sampler", daemon=True)
        self.rate_hz = rate_hz
        self.context = context
        self.buffer = buffer
        self.device_index = device_index
        self.stop_event = threading.Event()
        self.errors: dict[str, str] = {}
        self.handle = None
        self.gpu_name = ""
        self.gpu_uuid = ""
        self.driver_version = ""
        self._init()

    def _init(self) -> None:
        if pynvml is None:
            self.errors["pynvml"] = "nvidia-ml-py is not installed"
            return
        try:
            pynvml.nvmlInit()
            self.handle = pynvml.nvmlDeviceGetHandleByIndex(self.device_index)
            self.gpu_name = _call(pynvml.nvmlDeviceGetName, self.handle) or ""
            self.gpu_uuid = _call(pynvml.nvmlDeviceGetUUID, self.handle) or ""
            self.driver_version = _call(pynvml.nvmlSystemGetDriverVersion) or ""
        except Exception as exc:
            self.errors["nvml_init"] = repr(exc)

    def _sample(self) -> dict[str, Any] | None:
        if self.handle is None or pynvml is None:
            return None
        row: dict[str, Any] = {"source": "nvml"}
        power = _call(pynvml.nvmlDeviceGetPowerUsage, self.handle)
        if power is not None:
            row["power_w"] = power / 1000.0
        limit = _call(pynvml.nvmlDeviceGetPowerManagementLimit, self.handle)
        if limit is not None:
            row["power_limit_w"] = limit / 1000.0
        temp = _call(pynvml.nvmlDeviceGetTemperature, self.handle, pynvml.NVML_TEMPERATURE_GPU)
        if temp is not None:
            row["temp_gpu_c"] = float(temp)
        fan = _call(pynvml.nvmlDeviceGetFanSpeed, self.handle)
        if fan is not None:
            row["fan_pct"] = float(fan)
        util = _call(pynvml.nvmlDeviceGetUtilizationRates, self.handle)
        if util is not None:
            row["util_gpu_pct"] = float(util.gpu)
            row["util_mem_pct"] = float(util.memory)
        mem = _call(pynvml.nvmlDeviceGetMemoryInfo, self.handle)
        if mem is not None:
            row["mem_used_mib"] = mem.used / (1024.0**2)
            row["mem_total_mib"] = mem.total / (1024.0**2)
        clock_sm = _call(pynvml.nvmlDeviceGetClockInfo, self.handle, pynvml.NVML_CLOCK_SM)
        if clock_sm is not None:
            row["clock_sm_mhz"] = float(clock_sm)
        clock_mem = _call(pynvml.nvmlDeviceGetClockInfo, self.handle, pynvml.NVML_CLOCK_MEM)
        if clock_mem is not None:
            row["clock_mem_mhz"] = float(clock_mem)
        pstate = _call(pynvml.nvmlDeviceGetPerformanceState, self.handle)
        if pstate is not None:
            row["pstate"] = int(pstate)
        mask = _call(pynvml.nvmlDeviceGetCurrentClocksThrottleReasons, self.handle)
        if mask is not None:
            row["throttle_mask"] = int(mask)
            row["throttle_reasons"] = decode_throttle(int(mask))
        energy = _call(pynvml.nvmlDeviceGetTotalEnergyConsumption, self.handle)
        if energy is not None:
            row["energy_mj"] = float(energy)
        return row

    def run(self) -> None:
        period = 1.0 / max(self.rate_hz, 0.1)
        while not self.stop_event.is_set():
            started = time.perf_counter()
            ctx, phase_start = self.context.snapshot()
            row = self._sample()
            if row is not None:
                row["ts_perf"] = started
                row["ts_unix"] = time.time()
                row["phase_elapsed_s"] = started - phase_start
                row.update(ctx.as_dict())
                self.buffer.add(row)
            elapsed = time.perf_counter() - started
            self.stop_event.wait(max(0.0, period - elapsed))

    def stop(self) -> None:
        self.stop_event.set()


class SmiFallbackSampler(threading.Thread):
    def __init__(self, rate_hz: float, context: ContextBox, buffer: SampleBuffer, device_index: int = 0) -> None:
        super().__init__(name="smi-fallback-sampler", daemon=True)
        self.rate_hz = rate_hz
        self.context = context
        self.buffer = buffer
        self.device_index = device_index
        self.stop_event = threading.Event()
        self.errors: dict[str, str] = {}

    def _sample(self) -> dict[str, Any] | None:
        cmd = [
            "nvidia-smi",
            f"--id={self.device_index}",
            "--query-gpu=power.draw.instant,pcie.link.gen.gpucurrent,pcie.link.width.current,power.draw",
            "--format=csv,noheader,nounits",
        ]
        try:
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=2.0, check=False)
        except Exception as exc:
            self.errors["nvidia-smi"] = repr(exc)
            return None
        if proc.returncode != 0:
            self.errors["nvidia-smi"] = proc.stderr.strip() or proc.stdout.strip()
            return None
        parts = [part.strip() for part in proc.stdout.strip().split(",")]
        if len(parts) < 3:
            return None
        row: dict[str, Any] = {"source": "nvidia-smi"}
        for key, value in zip(("power_instant_w", "pcie_gen", "pcie_width", "power_smi_w"), parts, strict=False):
            try:
                row[key] = float(value)
            except ValueError:
                row[key] = None
        return row

    def run(self) -> None:
        period = 1.0 / max(self.rate_hz, 0.1)
        while not self.stop_event.is_set():
            started = time.perf_counter()
            ctx, phase_start = self.context.snapshot()
            row = self._sample()
            if row is not None:
                row["ts_perf"] = started
                row["ts_unix"] = time.time()
                row["phase_elapsed_s"] = started - phase_start
                row.update(ctx.as_dict())
                self.buffer.add(row)
            elapsed = time.perf_counter() - started
            self.stop_event.wait(max(0.0, period - elapsed))

    def stop(self) -> None:
        self.stop_event.set()


class SerialMeter(threading.Thread):
    def __init__(
        self,
        port: str,
        baud: int,
        pattern: str,
        context: ContextBox,
        buffer: SampleBuffer,
    ) -> None:
        super().__init__(name="serial-meter", daemon=True)
        self.port = port
        self.baud = baud
        self.pattern = re.compile(pattern)
        self.context = context
        self.buffer = buffer
        self.stop_event = threading.Event()
        self.errors: dict[str, str] = {}
        self.serial = None

    def _init(self) -> None:
        try:
            import serial

            self.serial = serial.Serial(self.port, self.baud, timeout=0.2)
        except Exception as exc:
            self.errors["serial"] = repr(exc)

    def run(self) -> None:
        if self.serial is None:
            self._init()
        if self.serial is None:
            return
        while not self.stop_event.is_set():
            try:
                line = self.serial.readline().decode("utf-8", errors="replace").strip()
            except Exception as exc:
                self.errors["serial_read"] = repr(exc)
                continue
            if not line:
                continue
            match = self.pattern.search(line)
            if not match:
                continue
            try:
                value = float(match.group("power"))
            except (ValueError, IndexError):
                continue
            started = time.perf_counter()
            ctx, phase_start = self.context.snapshot()
            row = {
                "source": "meter",
                "ts_perf": started,
                "ts_unix": time.time(),
                "phase_elapsed_s": started - phase_start,
                "power_w_meter": value,
                "raw_line": line,
            }
            row.update(ctx.as_dict())
            self.buffer.add(row)

    def stop(self) -> None:
        self.stop_event.set()
        if self.serial is not None:
            try:
                self.serial.close()
            except Exception:
                pass


class SystemSampler(threading.Thread):
    """Low-overhead Linux /proc sampling, with optional inference-process metrics."""
    def __init__(self, rate_hz: float, context: ContextBox, buffer: SampleBuffer) -> None:
        super().__init__(name="system-sampler", daemon=True)
        self.rate_hz, self.context, self.buffer = rate_hz, context, buffer
        self.stop_event = threading.Event()
        self.errors: dict[str, str] = {}
        self.pid: int | None = None
        self._host_previous = None
        self._process_previous = None

    def set_process(self, pid: int | None) -> None:
        self.pid = pid
        self._process_previous = None

    def _sample(self) -> dict[str, Any]:
        row: dict[str, Any] = {"source": "system", "server_pid": self.pid}
        values = [int(v) for v in Path("/proc/stat").read_text().splitlines()[0].split()[1:9]]
        total, idle = sum(values), values[3] + values[4]
        if self._host_previous is not None:
            previous_total, previous_idle = self._host_previous
            delta = total - previous_total
            row["host_cpu_pct"] = 100 * (1 - (idle - previous_idle) / delta) if delta > 0 else 0.0
        self._host_previous = total, idle
        memory = {}
        for line in Path("/proc/meminfo").read_text().splitlines():
            name, value = line.split(":", 1)
            memory[name] = int(value.strip().split()[0])
        row["host_mem_total_mib"] = memory["MemTotal"] / 1024
        row["host_mem_available_mib"] = memory["MemAvailable"] / 1024
        row["host_mem_used_mib"] = (memory["MemTotal"] - memory["MemAvailable"]) / 1024
        row["host_load_1m"] = float(Path("/proc/loadavg").read_text().split()[0])
        if self.pid is not None:
            try:
                stat = Path(f"/proc/{self.pid}/stat").read_text().rsplit(")", 1)[1].split()
                ticks = int(stat[11]) + int(stat[12])
                now = time.perf_counter()
                if self._process_previous is not None:
                    old_ticks, old_time = self._process_previous
                    row["process_cpu_pct"] = max(0, 100 * (ticks - old_ticks) /
                        os.sysconf("SC_CLK_TCK") / max(now - old_time, 1e-9))
                self._process_previous = ticks, now
                row["process_rss_mib"] = int(stat[21]) * os.sysconf("SC_PAGE_SIZE") / 1024**2
                for line in Path(f"/proc/{self.pid}/io").read_text().splitlines():
                    name, value = line.split(":", 1)
                    if name in {"read_bytes", "write_bytes"}:
                        row[f"process_{name}"] = int(value)
            except (OSError, ValueError, IndexError):
                # A process can exit between reads or restrict its /proc/io file.
                pass
        return row

    def run(self) -> None:
        while not self.stop_event.is_set():
            start = time.perf_counter()
            context, phase_start = self.context.snapshot()
            try:
                row = self._sample()
                row.update(context.as_dict(), ts_perf=start, ts_unix=time.time(),
                           phase_elapsed_s=start - phase_start)
                self.buffer.add(row)
            except (OSError, ValueError, IndexError) as exc:
                self.errors["system"] = repr(exc)
            self.stop_event.wait(max(0.0, 1 / self.rate_hz - (time.perf_counter() - start)))

    def stop(self) -> None:
        self.stop_event.set()


@dataclass
class CollectorSet:
    context: ContextBox
    nvml: NvmlSampler
    smi: SmiFallbackSampler
    meter: SerialMeter | None
    buffer: SampleBuffer
    errors: dict[str, str] = field(default_factory=dict)
    system: SystemSampler | None = None

    def start(self) -> None:
        self.nvml.start()
        self.smi.start()
        if self.meter is not None:
            self.meter.start()
        if self.system is not None:
            self.system.start()

    def stop(self) -> None:
        for thread in (self.nvml, self.smi, self.meter, self.system):
            if thread is not None:
                thread.stop()
        for thread in (self.nvml, self.smi, self.meter, self.system):
            if thread is not None:
                thread.join(timeout=5.0)
        self.errors.update(self.nvml.errors)
        self.errors.update(self.smi.errors)
        if self.meter is not None:
            self.errors.update(self.meter.errors)
        if self.system is not None:
            self.errors.update(self.system.errors)


def make_collectors(cfg: TelemetryConfig, context: ContextBox, buffer: SampleBuffer) -> CollectorSet:
    nvml = NvmlSampler(cfg.rate_hz, context, buffer, cfg.device_index)
    smi = SmiFallbackSampler(cfg.smi_fallback_hz, context, buffer, cfg.device_index)
    meter = None
    if cfg.serial_port:
        meter = SerialMeter(cfg.serial_port, cfg.serial_baud, cfg.serial_pattern, context, buffer)
    system = SystemSampler(cfg.system_rate_hz, context, buffer) if cfg.system_rate_hz > 0 else None
    return CollectorSet(context=context, nvml=nvml, smi=smi, meter=meter, buffer=buffer, system=system)


def probe_telemetry(rate_hz: float = 20.0) -> dict[str, Any]:
    context = ContextBox()
    buffer = SampleBuffer()
    collector = make_collectors(
        TelemetryConfig(rate_hz=rate_hz, smi_fallback_hz=2.0),
        context,
        buffer,
    )
    collector.start()
    time.sleep(1.2)
    collector.stop()
    rows = buffer.drain()
    nvml_rows = [row for row in rows if row.get("source") == "nvml"]
    smi_rows = [row for row in rows if row.get("source") == "nvidia-smi"]
    fields = sorted({key for row in nvml_rows for key in row if key not in {"ts_perf", "ts_unix", "source", "phase_elapsed_s", "trial_id", "phase", "engine_id", "model_label", "segment_label"}})
    return {
        "gpu_name": collector.nvml.gpu_name,
        "gpu_uuid": collector.nvml.gpu_uuid,
        "driver_version": collector.nvml.driver_version,
        "nvml_samples": len(nvml_rows),
        "smi_samples": len(smi_rows),
        "fields": fields,
        "errors": collector.errors,
        "last_nvml": nvml_rows[-1] if nvml_rows else None,
        "last_smi": smi_rows[-1] if smi_rows else None,
    }
