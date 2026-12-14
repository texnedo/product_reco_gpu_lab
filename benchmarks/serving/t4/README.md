# Staging T4 benchmark archive

These runs cover the same [128 fixed ESCI queries](queries.json) with one
sequential client, 10 warm-up queries per arm, and a fresh server for each
arm. The archived YAML uses the shared query list to reproduce the measured
order. Each result includes the original run ID, source revision and
available source hashes, settings, arm summaries, and paired comparisons.

| Experiment | Scenario | Results |
|---|---|---|
| Uncached caps 1, 2, 16, 32, and 64 | [YAML](uncached-batch-sweep/scenario.yaml) | [JSON](uncached-batch-sweep/results.json) |
| Candidate order versus length grouping at fixed caps | [YAML](length-aware-sweep/scenario.yaml) | [JSON](length-aware-sweep/results.json) |
| Cache off versus dynamic at cap 2, in both orders | [YAML](prefix-cache-batch2/scenario.yaml) | [JSON](prefix-cache-batch2/results.json) |
| Dynamic cache caps 1, 2, 4, 8, 16, 32, and 64, with a cap-2 repeat | [YAML](cached-batch-sweep/scenario.yaml) | [JSON](cached-batch-sweep/results.json) |
| Milestone confirmation at cap 4, with uncached caps 1 and 2 as controls | [YAML](milestone-batch4/scenario.yaml) | [JSON](milestone-batch4/results.json) |

To rerun the milestone on staging, set `DATA_DIR` and `MODEL_DIR` and
release the serving port before starting the runner.

```bash
./.venv/bin/python src/run_serving_experiment.py benchmarks/serving/t4/milestone-batch4/scenario.yaml
```

The benchmark runner writes raw per-request logs and full run reports to
`artifacts/serving/experiments/`. This archive keeps the replay inputs and
summarized results alongside the code. GPU memory figures are one-second
device samples collected during measurement where available.
