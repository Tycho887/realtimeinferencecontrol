# realtimeinferencecontrol

Experiment pipeline for measuring NVIDIA telemetry while running mistral.rs inference under
controlled LLM workloads, then building ARIMAX / grey-box plant models for later Kalman-filter
and MPC work.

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

Then:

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

The project has no unit-test suite. Verification is `rtic doctor`, the smoke experiment, and the
QC flags written by `rtic aggregate`.
