**Preliminary mistral.rs control and agent-swarm results, 23 November 2026**

The package executed 90 active minutes of experiments on an RTX 3080 10 GB using mistral.rs 0.9.5.
It completed 46 trials: all 18 planned control trials and 28 agent-swarm batches. There were 21,910
recorded requests including warmup, with no recorded request errors. The final second-pass 4B
swarm batches at eight and sixteen agents were skipped at the runtime cutoff.

An external termination interrupted the foreground runner. Its 27 completed trials were retained,
the unfinished event log was archived, and the remaining campaign resumed in the background.
The runtime budget excludes recovery downtime; wall elapsed time was 269.4 minutes. Each collection
session and the final analysis have archived source snapshots and timestamps.

The live controls change request admission or generation settings while a model stays loaded.
The engine's batching, prefill and KV-cache settings remain fixed. Each control uses five 30-second
segments, repeated twice:

- Concurrent-request limit: 1 → 4 → 1 → 8 → 1, with 512 prompt tokens and 64 requested output tokens.
- Poisson arrival rate: 2 → 8 → 2 → 16 → 2 requests/s, with the same prompt and output budgets.
- Output budget: 16 → 64 → 16 → 128 → 16 tokens, with two concurrent requests and 512 prompt tokens.

Existing requests finish under their original settings after a transition. New admissions follow
the new control. NVML is collected at approximately 20 Hz, nvidia-smi and engine metrics at 5 Hz,
and Linux CPU/memory measurements at 1 Hz. Control and streaming events retain UTC and monotonic
timestamps for later alignment with independently collected power.

The clearest reported-power response came from arrival rate. The table compares the last ten
seconds at eight requests/s with the average of the three low-rate segments in each repetition.
Swarm speedup compares the same 64-report workflow with its serial baseline.

| Deployment | Mean reported-power increase, 2 → 8 requests/s | Best observed swarm speedup |
|---|---:|---:|
| Qwen2.5 0.5B, BF16 | +36.8 W | 2.78× |
| Qwen3.5 2B, q4k | +83.4 W | 1.69× |
| Qwen3 4B, q4k | +57.7 W | 2.30× |

Power responses differ by model and control. Raising concurrency to eight lowered 0.5B reported
power by 29.1 W on average, while 4B power stayed nearly flat. Increasing the output budget from
16 to 128 lowered 0.5B reported power by 6.5 W, raised 2B power by 35.3 W, and changed 4B power by
about 1.9 W. These are NVIDIA telemetry measurements awaiting comparison with external power.
Model architecture, precision and engine settings differ, so this compares deployments rather
than isolating model size.

The swarm distributes 64 synthetic incident reports among 1, 2, 4, 8 or 16 agent sessions sharing
a loaded model. Workers extract incident IDs, services and severity, then verify their answers.
The host combines their counts and the model produces a final synthesis. All 1,792 verified reports
across 28 completed batches matched their known fields. This accuracy measures worker facts;
some coordinator prose invented totals despite correct combined counts, so the numeric results
come from the deterministic aggregation.

For 0.5B, the mean workflow time fell from 13.88 seconds with one agent to about 5.01 seconds with
sixteen. Gains plateaued around eight agents. The 2B model plateaued around four, consistent with
its three-sequence engine limit. The best 4B time was 9.85 seconds versus a 22.69-second matching
serial baseline; the 4B eight- and sixteen-agent results each have one repetition.

The fitting example uses `y[t] = c + a*y[t-1] + b*u[t-1]`, trained on repetition one and evaluated
on repetition two separately for every model/input/output combination. For 0.5B arrival-rate
control, held-out power RMSE was 16.4 W versus 19.6 W for persistence; its free-running rollout
RMSE was 17.8 W. This demonstrates identification from recorded inputs and provisional outputs.
The report explicitly distinguishes conditional one-step prediction from free-running simulation.

The package also supports background execution, checkpoint resume, bounded admission and logged
drops, signal cleanup, per-turn responses and scoring, corrected segment/counter aggregation,
and illustrative fitting. All 16 focused tests pass. Recorded cooldown failures and the recovery
gap remain visible in the data and report.

Useful artifacts:

- [Full report with control, swarm and fitting plots](../data/archive/preliminary-control-swarm-20261122/report.md)
- [Control effects and variability](../data/archive/preliminary-control-swarm-20261122/control_effects.csv)
- [Swarm timing, accuracy, power and queueing](../data/archive/preliminary-control-swarm-20261122/swarm_summary.csv)
- [Fitting metrics and parameters](../data/archive/preliminary-control-swarm-20261122/fit_arx_demo.json)
- [Swarm comparison figure](../data/archive/preliminary-control-swarm-20261122/plots/swarm_comparison.png)
- [Held-out arrival-rate power fits](../data/archive/preliminary-control-swarm-20261122/plots/arx_arrival_power.png)
- [Archived campaign configuration](../data/archive/preliminary-control-swarm-20261122/config.yaml)

The historical `rtic run` command used the
[archived campaign source](../data/archive/preliminary-control-swarm-20261122/source/).
For the current collector and ARIMAX workflow, see the [arrival-rate experiment](../README.md#arrival-rate-experiment).
