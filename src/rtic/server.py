from __future__ import annotations

import json
import os
import signal
import socket
import subprocess
import time
from pathlib import Path
from typing import Any

import httpx

from .config import EngineConfig, ServerConfig
from .cache import cached_snapshot


def free_port(host: str = "127.0.0.1") -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind((host, 0))
        return int(sock.getsockname()[1])


def _tail(path: Path, lines: int = 40) -> str:
    try:
        content = path.read_text(errors="replace").splitlines()
    except OSError:
        return ""
    return "\n".join(content[-lines:])


class MistralServer:
    def __init__(
        self,
        engine: EngineConfig,
        server: ServerConfig,
        log_path: Path,
        port: int | None = None,
    ) -> None:
        self.engine = engine
        self.server = server
        self.log_path = log_path
        self.port = port or server.port or free_port(server.host)
        self.process: subprocess.Popen | None = None
        self.command: list[str] = []
        self.load_seconds: float | None = None
        self.peak_vram_mib: float | None = None
        self.actual_max_model_len: int | None = None
        self.context_flag_supported: bool | None = None
        self._log_file = None
        self._client = httpx.Client(timeout=10.0)
        self.model_path = cached_snapshot(engine.model.model_id)
        # HF caches can contain a report advertising uncached quantization variants.
        # An explicit shard needs only the cached weights and config, not that inventory.
        if self.model_path and engine.model.from_uqff and (self.model_path / "uqff_report.json").exists():
            view = log_path.parent / "models" / engine.model.label
            view.mkdir(parents=True, exist_ok=True)
            for artifact in self.model_path.iterdir():
                if artifact.name == "uqff_report.json" or not artifact.exists():
                    continue
                target = view / artifact.name
                if not target.exists():
                    target.symlink_to(artifact.resolve(), target_is_directory=artifact.is_dir())
            self.model_path = view.resolve()

    @property
    def url(self) -> str:
        return f"http://{self.server.host}:{self.port}"

    def build_command(self, include_context: bool = True) -> list[str]:
        engine = self.engine
        command = [self.server.binary, "serve"]
        command += [
            "--max-seqs",
            str(engine.max_seqs),
            "--max-num-batched-tokens",
            str(engine.max_num_batched_tokens),
            "--max-prefill-chunk-tokens",
            str(engine.max_prefill_chunk_tokens),
            "--prefix-cache-n",
            str(engine.prefix_cache_n),
            "--paged-attn",
            engine.paged_attn,
            "--host",
            self.server.host,
            "--port",
            str(self.port),
        ]
        if engine.kv_cache:
            command += ["--kv-cache", engine.kv_cache]
        elif engine.gpu_memory_utilization is not None:
            command += ["--gpu-memory-utilization", str(engine.gpu_memory_utilization)]
        command += ["-m", str(self.model_path) if self.model_path else engine.model.model_id]
        if include_context and engine.max_model_len is not None:
            command += ["--max-model-len", str(engine.max_model_len)]
        if engine.model.from_uqff:
            command += ["--from-uqff", engine.model.from_uqff]
        command += list(engine.extra_args)
        return command

    def _spawn(self, command: list[str]) -> None:
        self.command = command
        self._log_file.write(f"$ {' '.join(command)}\n")
        self._log_file.flush()
        self.process = subprocess.Popen(
            command,
            stdout=self._log_file,
            stderr=subprocess.STDOUT,
            stdin=subprocess.DEVNULL,
            start_new_session=True,
            cwd=str(self.log_path.parent),
        )

    def _terminate(self) -> None:
        if self.process is None:
            return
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

    def start(self) -> None:
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self._log_file = self.log_path.open("a", encoding="utf-8")
        started = time.perf_counter()
        include_context = self.engine.max_model_len is not None
        self._spawn(self.build_command(include_context=include_context))
        try:
            self._wait_ready()
            self.context_flag_supported = include_context
        except Exception as exc:
            message = str(exc)
            if include_context and "max_model_len" in message and "not supported" in message:
                self._terminate()
                self._log_file.write("retrying without --max-model-len because the loader rejected it\n")
                self._log_file.flush()
                include_context = False
                self._spawn(self.build_command(include_context=False))
                try:
                    self._wait_ready()
                    self.context_flag_supported = False
                except Exception:
                    self.stop()
                    raise
            else:
                self.stop()
                raise
        self.load_seconds = time.perf_counter() - started
        self.peak_vram_mib = self._gpu_memory_used_mib()

    def _models(self) -> dict[str, Any] | None:
        try:
            response = self._client.get(f"{self.url}/v1/models")
        except Exception:
            return None
        if response.status_code != 200:
            return None
        try:
            return response.json()
        except ValueError:
            return None

    def _wait_ready(self) -> None:
        deadline = time.perf_counter() + self.server.startup_timeout_s
        last_error = ""
        while time.perf_counter() < deadline:
            if self.process is not None and self.process.poll() is not None:
                raise RuntimeError(
                    f"mistralrs exited with code {self.process.returncode}\n{_tail(self.log_path)}"
                )
            payload = self._models()
            if payload is not None:
                entries = payload.get("data") or []
                if entries:
                    entry = entries[0]
                    status = str(entry.get("status", "loaded"))
                    max_len = entry.get("max_model_len")
                    self.actual_max_model_len = int(max_len) if max_len is not None else None
                    if status in {"loaded", "ready"} and (
                        self.engine.max_model_len is None
                        or max_len is None
                        or int(max_len) == self.engine.max_model_len
                    ):
                        return
                    last_error = f"status={status} max_model_len={max_len}"
            time.sleep(1.0)
        raise RuntimeError(
            f"mistralrs did not become ready within {self.server.startup_timeout_s}s ({last_error})\n"
            f"{_tail(self.log_path)}"
        )

    def _gpu_memory_used_mib(self) -> float | None:
        try:
            proc = subprocess.run(
                ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                capture_output=True,
                text=True,
                timeout=3.0,
                check=False,
            )
            return float(proc.stdout.strip().splitlines()[0])
        except Exception:
            return None

    def stop(self) -> None:
        try:
            self._client.close()
        except Exception:
            pass
        self._terminate()
        if self._log_file is not None:
            self._log_file.close()
            self._log_file = None

    def __enter__(self) -> "MistralServer":
        self.start()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.stop()
