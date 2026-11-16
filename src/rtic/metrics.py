from __future__ import annotations

import re
import threading
import time
from typing import Any

import httpx

from .telemetry import ContextBox, SampleBuffer


METRIC_LINE = re.compile(r"^(?P<name>[a-zA-Z_:][a-zA-Z0-9_:]*)(?:\{(?P<labels>[^}]*)\})?\s+(?P<value>\S+)$")
KEEP_PREFIXES = ("mistralrs_",)
KEEP_NAMES = {
    "http_requests_in_flight",
    "http_requests_total",
    "mistralrs_request_outcomes_total",
}


class MetricsSampler(threading.Thread):
    def __init__(self, base_url: str, rate_hz: float, context: ContextBox, buffer: SampleBuffer) -> None:
        super().__init__(name="metrics-sampler", daemon=True)
        self.base_url = base_url.rstrip("/")
        self.rate_hz = rate_hz
        self.context = context
        self.buffer = buffer
        self.stop_event = threading.Event()
        self.errors: dict[str, str] = {}
        self._client = httpx.Client(timeout=3.0)

    @staticmethod
    def keep(name: str) -> bool:
        return name.startswith(KEEP_PREFIXES) or name in KEEP_NAMES

    def _scrape(self) -> list[dict[str, Any]]:
        try:
            response = self._client.get(f"{self.base_url}/metrics")
        except Exception as exc:
            self.errors["metrics_request"] = repr(exc)
            return []
        if response.status_code != 200:
            self.errors["metrics_status"] = f"{response.status_code}"
            return []
        rows: list[dict[str, Any]] = []
        started = time.perf_counter()
        for line in response.text.splitlines():
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            match = METRIC_LINE.match(line)
            if not match:
                continue
            name = match.group("name")
            if not self.keep(name):
                continue
            try:
                value = float(match.group("value"))
            except ValueError:
                continue
            rows.append(
                {
                    "source": "metrics",
                    "ts_perf": started,
                    "ts_unix": time.time(),
                    "name": name,
                    "labels": match.group("labels") or "",
                    "value": value,
                }
            )
        return rows

    def run(self) -> None:
        period = 1.0 / max(self.rate_hz, 0.1)
        while not self.stop_event.is_set():
            started = time.perf_counter()
            ctx, phase_start = self.context.snapshot()
            for row in self._scrape():
                row["phase_elapsed_s"] = started - phase_start
                row.update(ctx.as_dict())
                self.buffer.add(row)
            elapsed = time.perf_counter() - started
            self.stop_event.wait(max(0.0, period - elapsed))

    def stop(self) -> None:
        self.stop_event.set()
        try:
            self._client.close()
        except Exception:
            pass


def probe_metrics(base_url: str) -> dict[str, Any]:
    url = base_url.rstrip("/") + "/metrics"
    try:
        response = httpx.get(url, timeout=3.0)
    except Exception as exc:
        return {"ok": False, "error": repr(exc), "names": []}
    names = sorted(
        {
            match.group("name")
            for line in response.text.splitlines()
            if (match := METRIC_LINE.match(line.strip()))
        }
    )
    return {
        "ok": response.status_code == 200,
        "status": response.status_code,
        "names": names,
        "count": len(names),
    }
