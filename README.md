# realtimeinferencecontrol

[Preliminary control and swarm results](docs/preliminary_results_20261123.md)

Testing package for executing mistral.rs experiments with controlled inputs and collecting
NVIDIA and Linux telemetry. Independently recorded power measurements can be aligned later
using the exported timestamps. Model fitting demonstrates the input/output identification
workflow for subsequent plant modelling and control work.

## What it does

- Starts `mistralrs serve` with a fixed engine configuration.
- Drives `/v1/completions` with a controlled workload: concurrency or Poisson arrivals, exact
  prompt lengths, fixed output lengths, sampling temperature, and seeds.
- Samples NVML at 20 Hz (power, temperature, fan, clocks, utilisation, throttle reasons, energy)
  and `GET /metrics` at 5 Hz (running/waiting sequences, KV-cache occupancy, token counters).
- Records per-request TTFT, inter-token latency, completion time and token usage on the same
  monotonic clock.
- Writes raw Parquet per trial plus a 1 s windowed modelling frame and per-trial aggregates.
- Provides ARIMAX, grey-box and step-response fitting hooks, QC flags, and model comparison.

## Models

| Label | Checkpoint | Loader | Notes |
|---|---|---|---|
| `qwen2.5-0.5b` | `unsloth/Qwen2.5-0.5B-Instruct` | BF16 | Bring-up / smallest anchor |
| `qwen3.5-2b` | `mistralrs-community/Qwen3.5-2B-UQFF` | `--from-uqff q4k-0.uqff` | Supported 2B Qwen3.5 |
| `qwen3-4b` | `mistralrs-community/Qwen3-4B-UQFF` | `--from-uqff q4k-0.uqff` | Largest model |

The originally requested `cyankiwi/Qwen3.5-2B-AWQ-BF16-INT4` checkpoint is not supported by
mistral.rs 0.9.5/0.10.0: it is a 4-bit compressed-tensors `pack-quantized` checkpoint, while
mistral.rs only implements compressed-tensors FP8 and NVFP4. The prebuilt UQFF above uses the
same Qwen3.5-2B base model and loads with the installed binary.

Model size and quantisation are confounded: 0.5B is BF16, while 2B and 4B are q4k. The
comparison is deployment-oriented, not a clean size ablation.

## Install

```bash
uv sync
uv run rtic doctor --config configs/smoke.yaml
```

## Quick start

For the live request-control and agent-swarm campaign:

```bash
# Short hardware and API check across all three models
uv run rtic run --config configs/preliminary_control_swarm_smoke.yaml

# Repeated control traces and scored document-analysis workloads
uv run rtic run --config configs/preliminary_control_swarm.yaml --max-runtime-minutes 90

# Detach a long campaign and preserve its output in data/runs/<run-id>.log
uv run rtic run --config configs/preliminary_control_swarm.yaml --run-id preliminary --background

# Recover a stopped campaign; model settings and the trial plan must match
uv run rtic run --config configs/preliminary_control_swarm.yaml --run-id preliminary --resume --background
```

The campaign changes concurrent-request admission, Poisson arrival rate, and requested output
length while each model stays loaded. Existing requests finish after a control change; the
dispatcher does not drain between segments. Engine batching and prefill flags remain fixed.
Each control has five 30-second segments and two repetitions. First passes across all three
models precede additional repetitions.

The swarm processes 64 reproducible synthetic incident reports with 1, 2, 4, 8, and 16 concurrent
agent sessions. Every report gets an extraction turn and a verification turn, followed by a
coordinator synthesis of the combined counts. The same task set is used on every model. Results
include correctness, useful reports/s, full-workflow speedup, reported power, and queueing.
Agent sessions share a loaded model; running sequences remain subject to its configured limit.

The campaign writes `report.md`, control plots, `control_levels.csv`, `control_effects.csv`,
`swarm_summary.csv`, and `fit_arx_demo.json` automatically. Raw trial files additionally include
`controls.parquet`, `request_events.parquet`, `request_events.jsonl`, `system.parquet`, and
`swarm_results.jsonl`. UTC and monotonic timestamps support later alignment with independently
recorded external power. Streamed content chunks are labelled as a throughput proxy when server
token usage is unavailable; they can differ from model tokens, particularly during reasoning.
Linux host and server-process CPU/memory telemetry is sampled from `/proc` at 1 Hz.

The runtime limit includes model startup and stops new admissions at the deadline, with up to
30 seconds for final drainage. Each finished trial is checkpointed; skipped and partial trials
are identified in `run.json`. Existing run directories cannot be overwritten by a campaign.
Run from a quiet GPU host; the local WSL GPU remains shared with Windows applications.
Resume retains completed trials, archives unfinished trial files under `interrupted/`, and
uses the remaining active-runtime budget inferred from checkpoints and the event log. Recovery
downtime is excluded from that budget and recorded separately from wall elapsed time. Source
snapshots and clock anchors are recorded for each resumed session. A live campaign cannot be
resumed concurrently. SIGTERM triggers checkpoint cleanup; a detached campaign survives the
lifetime of the terminal or execution tool that launches it.

Cached model and tokenizer snapshots are used locally when available. For explicit UQFF shards,
the runner creates symlinks inside the run directory without the cache inventory manifest,
which can advertise quantization variants absent from a partial Hugging Face cache. Original
cached files are preserved and checkpoint revisions are recorded.

```bash
# Small end-to-end run (one model, four short trials)
uv run rtic run --config configs/smoke.yaml --aggregate

# 2B-only smoke run (needs the memory settings below)
uv run rtic run --config configs/smoke_2b.yaml --aggregate

# Same short anchor grid across 0.5B, 2B and 4B
uv run rtic run --config configs/model_comparison_smoke.yaml --aggregate

# Steady-state map for the 0.5B model
uv run rtic run --config configs/steady_state.yaml --aggregate

# Step/PRBS schedule for dynamic identification
uv run rtic run --config configs/step_response.yaml --aggregate

# Idle -> load -> idle characterisation of power channels
uv run rtic run --config configs/telemetry_characterization.yaml --aggregate

# Same anchor grid across 0.5B, 2B and 4B
uv run rtic run --config configs/model_comparison.yaml --aggregate
```

For steady-state configurations, fit and plot the resulting data:

```bash
RUN=$(ls -dt data/runs/* | head -1)
uv run rtic fit arimax --run "$RUN"
uv run rtic fit greybox --run "$RUN"
uv run rtic fit step --run "$RUN"
uv run rtic plot --run "$RUN"
uv run rtic compare --runs data/runs/<run-a> data/runs/<run-b> --plot
```

`rtic run --dry-run` prints the engine groups and trial count without touching the GPU.

## Experiment designs

- `steady_state`: seeded Latin-hypercube over concurrency, prompt tokens, output tokens and
  temperature, plus explicit anchor points. Repeats and randomised order.
- `steps`: open-loop arrival-rate or closed-loop concurrency steps for delay/time-constant
  identification. Use longer segments for thermal dynamics and shorter PRBS segments for
  power/clock dynamics.
- `telemetry`: idle/load/idle cycles to characterise power channels and compare instantaneous,
  average and integrated energy.
- `model_comparison`: the same anchor grid per model. Keep datasets separate; compare fitted
  properties, not pooled raw traces.

## Data layout

```text
data/runs/<run_id>/
  meta.json              # environment, versions, models, commands
  config.yaml            # resolved experiment config
  trials.parquet         # factors and trial metadata
  trials_qc.parquet      # QC flags per trial
  telemetry.parquet      # raw NVML / nvidia-smi / meter rows
  metrics.parquet        # raw Prometheus samples
  requests.parquet       # per-request timing and token usage
  windowed.parquet       # 1 s grid for ARIMAX
  model_frame.parquet    # per-trial/per-segment aggregates
  qc.json
  server.log
  raw/<trial_id>/        # incremental per-trial artifacts
  plots/
```

Key modelling columns in `windowed.parquet`:

- inputs: `concurrency`, `arrival_rate`, `prompt_tokens`, `max_tokens`, `temperature`
- observed plant: `power_w`, `power_instant_w`, `temp_gpu_c`, `fan_pct`, `clock_sm_mhz`,
  `util_gpu_pct`
- engine state: `mistralrs_sequences_running/waiting`, `mistralrs_kv_cache_blocks_active`,
  `mistralrs_requests_pending_admission`
- throughput: `tokens_per_s`, `completion_tokens`, `requests_completed`, `ttft_ms_mean`

## Environment notes (WSL2, RTX 3080 10 GB)

- Always use an explicit `--kv-cache` (for example `1GiB` or `2GiB`). With automatic memory
  planning, the engine fills the whole budget with KV cache and rejects requests with
  "Memory pressure prevented forward admission". `kv_cache` is set in the engine configs.
- The Qwen3.5-2B multimodal loader estimates a large activation budget for its vision tower.
  On this 10 GB GPU it only fits with `max_seqs: 3`, `max_num_batched_tokens: 128`,
  `max_prefill_chunk_tokens: 128` and `kv_cache: 1GiB`. Larger settings fail before load.
- `--gpu-memory-utilization` and `--kv-cache` are mutually exclusive in mistral.rs 0.9.5.
- `--max-model-len` is rejected by some 0.9.5 model loaders. The runner retries without it and
  records `context_flag_supported`; prompt length remains a controlled factor.
- `fan.speed` works under load (observed 55-70 %) but reads 0 % at idle. `temperature.memory` is
  unavailable. Power limits and clock locking are not settable from WSL2; treat the power cap as
  a host-side covariate.
- The GPU is shared with the Windows host. Check the idle baseline and QC flags; do not run
  graphics-heavy host applications during experiments.
- The server reports `/v1/models` without `max_model_len` in 0.9.5; the runner records what is
  available.

## Suggested workflow

1. `rtic doctor`, then the smoke config.
2. Run `telemetry_characterization` to quantify telemetry noise and response lag.
3. Run `steady_state` for the static map, then `step_response` for dynamics.
4. Aggregate, inspect QC flags and plots, then fit ARIMAX/grey-box models.
5. Repeat the anchor grid on each model and use `rtic compare`.
6. Feed the fitted model and covariances into the Kalman filter / MPC layer.

## Tests

Run `uv run python -m unittest discover -s tests -v` for mock-streaming control, overload,
cancellation, counter-reset, segment-boundary, cache, swarm scoring, and ARX checks. Then use
`rtic doctor` and the campaign smoke experiment for hardware/API verification.

Aggregation version 2 builds bins separately inside actual segment windows, integrates power
over the actual duration including partial bins, and preserves cumulative-counter increments
between bins. Cooldown QC reads `windows.cooldown`; NVML sample QC covers measurement time.
The original raw artifacts remain usable. Running `rtic aggregate` explicitly regenerates
derived frames using these corrected definitions; previously saved fit files are not refreshed
automatically.
