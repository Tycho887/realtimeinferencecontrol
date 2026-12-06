# realtimeinferencecontrol

[Preliminary control and swarm results](docs/preliminary_results_20261123.md)

The Plant API starts an inference engine, collects live telemetry, and applies supported
controls. The experiment runner records workload commands and observations for offline
system identification. The arrival-rate profile identifies a single-GPU power model for
future linear MPC.

## Layout

```text
src/plantapi/        # the API: portable, no machine-specific defaults
  plant.py           #   InferencePlant: serve/update/measure/set_context/drain/close
  collector.py       #   NVML and Prometheus samplers
  workload.py        #   PromptFactory, Segment, run_schedule (closed/open admission)
experiment.py        # runs experiments against the plant and writes Parquet
analysis/            # offline consumers of the saved parquet (never imported by plantapi)
  arimax.py          #   train, select and validate the arrival-rate plant model
  fit.py             #   exploratory static and step-response fits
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
  (`max_active_seqs`, `spec_tokens`, `max_scheduled_tokens`) require a runtime control interface.
  The mistral.rs 0.9.5 backend passes its sequence, token, and prefill limits at process startup
  and reports live scheduler changes as unapplied. The workload runner varies client admission
  rate or concurrency and new requests' output budgets during inference. This changes the
  offered load and can change the batches the engine forms.
- `drain(include_diagnostics=True)` includes collector events such as sampling gaps,
  missing power readings, and failed Prometheus scrapes.

## Background and 8B inference power

Save the pinned checkpoint and tokenizer under `data/models/llama-3.1-8b-q4_k_m/` as
`model.gguf` and `tokenizer.json`. The runner checks both SHA-256 hashes before launch.
[Llama 3.1 8B Instruct Q4_K_M checkpoint](https://huggingface.co/bartowski/Meta-Llama-3.1-8B-Instruct-GGUF/resolve/bf5b95e96dac0462e2a09145ec66cae9a3f12067/Meta-Llama-3.1-8B-Instruct-Q4_K_M.gguf) · [Matching tokenizer](https://huggingface.co/unsloth/Meta-Llama-3.1-8B-Instruct-bnb-4bit/resolve/f15c379fb32bb402fa06a7ae9aecb1febf4b79ec/tokenizer.json)

```bash
uv run python experiment.py --profile power-8b
```

The power campaign pairs server-off samples with loaded idle and 1, 2, and 4 concurrent
requests over three blocks. Each run contains `summary.md`, `power.png`, and the
measurements and configuration under `raw/`. Add `--background-only` to collect three
server-off windows without the model files. Regenerate the report with
`uv run python -m analysis.power data/runs/your-power-run-id`.

Fit a pilot power forecast from a completed campaign with
`uv run python -m analysis.power_arimax data/runs/your-power-run-id`.
The command uses the logged concurrency limits, evaluates each of the three blocks
using the other two for training, and saves the model and forecast report under
`arimax/` inside the run directory.

## Arrival-rate experiment

With a CUDA-enabled mistral.rs 0.9.5 binary and the
`unsloth/Qwen2.5-0.5B-Instruct` checkpoint in the local Hugging Face cache, run the short
smoke test and then the full campaign.

```bash
uv sync
uv run python experiment.py --profile arrival-rate --smoke
uv run python experiment.py --profile arrival-rate --seed 13
```

Each of the eight trials follows baseline, warmup, measurement, and cooldown. During
measurement it visits all combinations of 2, 4, 8 and 12 requests/s with 5, 10, 15 and
20 second dwell times. Prompt and output budgets stay at 512 and 64 tokens. The runner
assigns four trials to training, two to model selection, and two to final validation.

Each run writes `telemetry.parquet`, `metrics.parquet`, `requests.parquet`,
`controls.parquet`, and `meta.json` under `data/runs/<run_id>/`. Use `--output-root`
to change the parent directory. Controls record actual transition times and request
admission counts. Telemetry carries trial and phase labels. Sampling diagnostics go
into `collector.parquet` when present.
Older runs and the earlier smoke test are in `data/archive/`.

## Fit and validate

```bash
run_dir=data/runs/your-run-id  # use the directory printed by experiment.py
uv run python -m analysis.arimax fit --run-dir "$run_dir" --output-dir "$run_dir/arimax"
uv run python -m analysis.arimax validate --run-dir "$run_dir" --output-dir "$run_dir/arimax"
```

The fitter aligns the commanded arrival rate and NVML-reported power to one-second bins.
It fits stationary ARIMAX models using command-rate lags and resets state between trials
and across telemetry gaps. `model.json` contains the parameters, input ordering, scaling,
and state-space matrices. `candidates.json` records the model-selection scores.

Validation evaluates 1-, 5-, and 10-second forecasts against persistence and a static
command-to-power regression, alongside free-running trial simulations. It writes
`validation.json`, prediction Parquet tables, and `validation.png`. To pass, 5-second RMSE
must improve on the stronger baseline by at least 5%. At 1 and 10 seconds, RMSE can be up
to 5% higher than the stronger baseline. The result covers reported GPU power for this
deployment over the tested arrival rates.

For a pilot on an archived deployment, pass `--archived-pilot --archived-model` to
both commands. The archived campaign has two arrival-rate repetitions per model.
The fitter selects by training AICc on repetition one and evaluates on repetition two.

```bash
run_dir=data/archive/preliminary-control-swarm-20261122
model=qwen3-4b
for step in fit validate; do
  uv run python -m analysis.arimax "$step" --run-dir "$run_dir" \
    --archived-pilot --archived-model "$model" --output-dir "$run_dir/arimax-comparison/$model"
done
```

Run `uv run python experiment.py` for the original steady-state and step-response
schedules. `analysis/fit.py` and `analysis/plot.py` still provide exploratory analysis.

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
