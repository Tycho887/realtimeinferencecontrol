from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import uuid
from datetime import datetime, timezone
from pathlib import Path

from .aggregate import aggregate_run
from .compare import compare_runs
from .config import load_run_config
from .fit import fit_arimax, fit_greybox, fit_step_response
from .plot import plot_comparison, plot_power_throughput, plot_trial
from .runner import run_experiment
from .telemetry import probe_telemetry


def _print(payload) -> None:
    print(json.dumps(payload, indent=2, default=str))


def _server_help(binary: str) -> str:
    try:
        proc = subprocess.run([binary, "serve", "--help"], capture_output=True, text=True, timeout=30, check=False)
        return proc.stdout + proc.stderr
    except Exception as exc:
        return repr(exc)


def cmd_doctor(args: argparse.Namespace) -> int:
    config_path = args.config
    payload: dict = {}
    if config_path:
        cfg = load_run_config(config_path)
        payload["config"] = str(Path(config_path).resolve())
        payload["models"] = {
            label: {
                "model_id": model.model_id,
                "from_uqff": model.from_uqff,
                "architecture": model.architecture,
                "quantization": model.quantization,
            }
            for label, model in cfg.models.items()
        }
        payload["engines"] = [
            {
                "engine_id": engine.engine_id,
                "model": engine.model.label,
                "max_model_len": engine.max_model_len,
                "max_seqs": engine.max_seqs,
            }
            for engine in cfg.engines
        ]
        payload["server_version"] = subprocess.run(
            [cfg.server.binary, "--version"], capture_output=True, text=True, check=False
        ).stdout.strip()
        help_text = _server_help(cfg.server.binary)
        required = [
            "--max-model-len",
            "--max-seqs",
            "--max-num-batched-tokens",
            "--max-prefill-chunk-tokens",
            "--prefix-cache-n",
            "--paged-attn",
            "--from-uqff",
        ]
        payload["server_flags"] = {flag: flag in help_text for flag in required}
        try:
            payload["disk_free_gb"] = round(shutil.disk_usage(cfg.output_root).free / 1e9, 1)
        except OSError:
            probe_path = cfg.output_root.parent if cfg.output_root.parent.exists() else Path.cwd()
            payload["disk_free_gb"] = round(shutil.disk_usage(probe_path).free / 1e9, 1)
    payload["telemetry"] = probe_telemetry(rate_hz=20.0)
    if config_path and args.check_tokenizers:
        from tokenizers import Tokenizer

        checks = {}
        for label, model in cfg.models.items():
            try:
                tokenizer = Tokenizer.from_pretrained(model.tokenizer_id)
                checks[label] = {"ok": True, "vocab": tokenizer.get_vocab_size()}
            except Exception as exc:
                checks[label] = {"ok": False, "error": repr(exc)}
        payload["tokenizers"] = checks
    _print(payload)
    telemetry = payload["telemetry"]
    return 0 if not telemetry.get("errors") else 1


def cmd_run(args: argparse.Namespace) -> int:
    cfg = load_run_config(args.config)
    if args.background:
        if args.dry_run or cfg.design.get("type") != "campaign":
            raise ValueError("--background requires a campaign and no --dry-run")
        if args.resume and not args.run_id:
            raise ValueError("--resume requires --run-id")
        run_id = args.run_id or f"{datetime.now(timezone.utc):%Y%m%d-%H%M%S}-{cfg.name}-{uuid.uuid4().hex[:6]}"
        cfg.output_root.mkdir(parents=True, exist_ok=True)
        log = cfg.output_root / f"{run_id}.log"
        command = [sys.executable, "-m", "rtic", "run", "--config", str(Path(args.config).resolve()), "--run-id", run_id]
        if args.resume:
            command.append("--resume")
        if args.max_runtime_minutes is not None:
            command += ["--max-runtime-minutes", str(args.max_runtime_minutes)]
        with log.open("a") as output:
            process = subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=output,
                stderr=subprocess.STDOUT, start_new_session=True)
        _print({"pid": process.pid, "run_dir": str(cfg.output_root / run_id), "log": str(log)})
        return 0
    run_dir = run_experiment(cfg, run_id=args.run_id, dry_run=args.dry_run,
                             max_runtime_minutes=args.max_runtime_minutes, resume=args.resume)
    if args.dry_run:
        return 0
    print(f"run directory: {run_dir}")
    if args.aggregate and cfg.design.get("type") != "campaign":
        aggregate_run(run_dir)
        print(f"aggregated: {run_dir}")
    return 0


def cmd_aggregate(args: argparse.Namespace) -> int:
    run_dir = aggregate_run(Path(args.run))
    print(f"aggregated: {run_dir}")
    return 0


def cmd_fit(args: argparse.Namespace) -> int:
    run_dir = Path(args.run)
    if args.kind == "arimax":
        payload = fit_arimax(run_dir, args.model, max_p=args.max_p, max_q=args.max_q)
    elif args.kind == "greybox":
        payload = fit_greybox(run_dir, args.model)
    elif args.kind == "step":
        payload = fit_step_response(run_dir, args.model)
    else:
        raise ValueError(args.kind)
    _print(payload)
    return 0


def cmd_compare(args: argparse.Namespace) -> int:
    summary = compare_runs([Path(path) for path in args.runs], output_dir=args.output)
    print(summary.to_string(index=False))
    if args.plot:
        output = Path(args.output) if args.output else Path(args.runs[0])
        print(f"plot: {plot_comparison([Path(path) for path in args.runs], output)}")
    return 0


def cmd_plot(args: argparse.Namespace) -> int:
    run_dir = Path(args.run)
    paths = plot_trial(run_dir, trial_id=args.trial)
    throughput = plot_power_throughput(run_dir)
    if throughput:
        paths.append(throughput)
    for path in paths:
        print(path)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="rtic", description="mistral.rs telemetry experiment pipeline")
    subparsers = parser.add_subparsers(dest="command", required=True)

    doctor = subparsers.add_parser("doctor", help="check GPU telemetry, server binary, models and disk")
    doctor.add_argument("--config", default="configs/smoke.yaml")
    doctor.add_argument("--check-tokenizers", action="store_true")
    doctor.set_defaults(func=cmd_doctor)

    run = subparsers.add_parser("run", help="run an experiment")
    run.add_argument("--config", required=True)
    run.add_argument("--run-id", default=None)
    run.add_argument("--dry-run", action="store_true")
    run.add_argument("--aggregate", action="store_true")
    run.add_argument("--max-runtime-minutes", type=float, default=None,
                     help="campaign admission deadline, including model startup")
    run.add_argument("--background", action="store_true", help="detach campaign with a persistent log")
    run.add_argument("--resume", action="store_true", help="resume a checkpointed campaign using its remaining active runtime")
    run.set_defaults(func=cmd_run)

    aggregate = subparsers.add_parser("aggregate", help="build windowed and model frames")
    aggregate.add_argument("--run", required=True)
    aggregate.set_defaults(func=cmd_aggregate)

    fit = subparsers.add_parser("fit", help="fit ARIMAX, greybox or step-response models")
    fit_sub = fit.add_subparsers(dest="kind", required=True)
    arimax = fit_sub.add_parser("arimax")
    arimax.add_argument("--run", required=True)
    arimax.add_argument("--model", default=None)
    arimax.add_argument("--max-p", type=int, default=2)
    arimax.add_argument("--max-q", type=int, default=2)
    arimax.set_defaults(func=cmd_fit)
    greybox = fit_sub.add_parser("greybox")
    greybox.add_argument("--run", required=True)
    greybox.add_argument("--model", default=None)
    greybox.set_defaults(func=cmd_fit)
    step = fit_sub.add_parser("step")
    step.add_argument("--run", required=True)
    step.add_argument("--model", default=None)
    step.set_defaults(func=cmd_fit)

    compare = subparsers.add_parser("compare", help="compare model runs")
    compare.add_argument("--runs", nargs="+", required=True)
    compare.add_argument("--output", default=None)
    compare.add_argument("--plot", action="store_true")
    compare.set_defaults(func=cmd_compare)

    plot = subparsers.add_parser("plot", help="plot a run")
    plot.add_argument("--run", required=True)
    plot.add_argument("--trial", default=None)
    plot.set_defaults(func=cmd_plot)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
