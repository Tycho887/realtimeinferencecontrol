# realtimeinferencecontrol

[Preliminary control and swarm results](docs/preliminary_results_20261123.md)

Plant API for GPU inference control plus experiment and analysis scripts built on top of it.
The goal is a reusable API others can use to dynamically control GPU clusters: all interaction
with the inference engine and all telemetry measurement lives in one package
(`src/plantapi/`); everything else is a consumer of that API.

## Layout

```text
src/plantapi/        # the API: portable, no machine-specific defaults
  plant.py           #   InferencePlant: serve/update/measure/set_context/drain/close
  workload.py        #   PromptFactory, Segment, run_schedule (closed/open admission)
experiment.py        # runs experiments against the plant, writes parquet (no CLI: edit constants)
analysis/            # offline consumers of the saved parquet (never imported by plantapi)
  fit.py             #   grey-box, step-response, ARIMAX fits
  plot.py            #   per-trial traces and power-vs-throughput scatter
tests/               # pure-logic tests (no GPU needed)
```

## The plant API

```python
from plantapi import InferencePlant, PlantConfig, PlantAction

with InferencePlant(PlantConfig(model_id="unsloth/Qwen2.5-0.5B-Instruct", kv_cache="1GiB")) as plant:
    plant.set_context(trial_id="t0", phase="measure")   # label sampled telemetry
    state = plant.measure()                             # instant PlantState snapshot
    plant.update(PlantAction(power_limit_w=250))        # NVML actuation
    rows = plant.drain()                                # buffered NVML + /metrics rows
```

- `serve()` spawns the engine subprocess (mistralrs by default), waits for health, and starts
  background NVML and `/metrics` samplers.
- `measure()` returns a `PlantState`: instant and delta-energy average power, temperature,
  SM/memory utilisation, clocks, and engine requests-in-flight. Per-request latency
  (TTFT/ITL) is measured client-side by `plantapi.workload`.
- `update(action)` applies hardware knobs (power limit, locked clocks). Scheduler knobs
  (`max_active_seqs`, `spec_tokens`, `max_scheduled_tokens`) need an engine with a runtime
  control interface; backends without one (mistralrs) report them as unapplied. The backend
  seam (`EngineBackend` protocol) allows a vLLM backend later without changing API consumers.

## Running an experiment

Edit the configuration block at the top of `experiment.py` (model, protocol, which
experiments) and run:

```bash
uv sync
uv run python experiment.py
```

Each trial follows baseline → warmup → measure (segment schedule) → cooldown-to-idle, and the
run writes `data/runs/<run_id>/{telemetry,metrics,requests,controls}.parquet` plus
`meta.json`. Telemetry rows carry `trial_id`/`phase`/`segment_label` context labels.

## Analysis

Set `RUN_DIR` at the top of the scripts (or leave `None` for the newest run) and run:

```bash
uv run python analysis/fit.py    # writes fit_*.json into the run dir
uv run python analysis/plot.py   # writes plots/ into the run dir
```

## Tests

```bash
uv run pytest
```

## Models tried so far

| Checkpoint | Loader | Notes |
|---|---|---|
| `unsloth/Qwen2.5-0.5B-Instruct` | BF16 | Bring-up / smallest anchor |
| `mistralrs-community/Qwen3.5-2B-UQFF` | `--from-uqff q4k-0.uqff` | Supported 2B Qwen3.5 |
| `mistralrs-community/Qwen3-4B-UQFF` | `--from-uqff q4k-0.uqff` | Largest model |

Model size and quantisation are confounded: 0.5B is BF16, while 2B and 4B are q4k.

## Environment notes (WSL2, RTX 3080 10 GB)

- Always use an explicit `--kv-cache` (e.g. `kv_cache="1GiB"`). With automatic memory
  planning, mistral.rs fills the whole budget with KV cache and rejects requests with
  "Memory pressure prevented forward admission".
- `--gpu-memory-utilization` and `--kv-cache` are mutually exclusive in mistral.rs 0.9.5.
- `--max-model-len` is rejected by some 0.9.5 model loaders; leave `max_model_len=None`.
- Power limits and clock locking are not settable from WSL2; `update()` hardware knobs
  require a native Linux host (or appropriate driver support).
- The Qwen3.5-2B multimodal loader only fits on 10 GB with `max_seqs=3`,
  `max_num_batched_tokens=128`, `max_prefill_chunk_tokens=128`, `kv_cache="1GiB"`.
- The GPU is shared with the Windows host; check the idle baseline before trusting power data.
