---
name: esci-staging-validation
description: Restart the ESCI serving lab on gpu-lab, run a seeded client replay, and verify inference and diagnostics on the staging T4. Use when asked to run a staging smoke test or benchmark.
---

# Validate ESCI serving on staging

Use the configured `ssh gpu-lab` alias. The checkout is normally at
`~/product_reco_gpu_lab`. Launch from that checkout with its existing
`.venv`. Read [the launcher documentation](../../README.md#run-the-minimal-serving-prototype)
for environment overrides and defaults.

1. **Preflight.** Check the remote checkout, revision, working tree, virtual
   environment, and `nvidia-smi`. Identify existing server and simulator processes by full
   command and confirm their working directory belongs to the staging lab.
   Reuse the configured dataset and model directories or recover them from a
   prior startup record. Verify the paths before stopping an active run. For
   version validation, prepare the intended revision before interrupting the
   existing service and record any uncommitted changes being tested.
2. **Stop the old run.** For an authorized staging restart, send `TERM` to
   the identified client PIDs first, including clients waiting to reconnect,
   then to the identified server PIDs. Verify those processes exited and the
   serving port is free. If a process remains, inspect it before escalating.
   Coordinate with its supervisor if it is configured to restart.
3. **Start the server.** Set `DATA_DIR` and `MODEL_DIR` in the remote
   environment. Run `./scripts/run_server.sh` in a persistent remote session
   or a detached process with stdout and stderr redirected to a dedicated log.
   The launcher pulls with fast-forward only by default. Use `GIT_PULL=0`
   when validating an already selected revision. Record the resulting commit,
   server PID, console path, and diagnostics JSONL path.
4. **Verify readiness.** Set a startup deadline appropriate to the model and
   bank size. Wait for a successful `GET /queries` with a nonzero query count
   from the new server. Check its process and console log if startup stalls.
   Confirm the effective settings in the new startup record and check that
   `GET /metrics` succeeds. Use the configured port if it differs from 8000.
5. **Run the client.** Use `GIT_PULL=0 ./scripts/run_client.sh` so it uses the
   server's checkout revision. For a smoke test, use a small `QUERY_LIMIT`
   within the available bank, for example 10. For a benchmark, use the
   requested limit and seed. Use a distinct results JSONL path for each run.
   Bound the total client run time as well as individual requests. The
   simulator can wait through an outage and begin another replay, so check
   server health and logs if it enters reconnect mode.
6. **Decide and report.** A smoke pass requires the expected number of
   successful `reranked` results in one replay, no logged errors, and
   server diagnostics showing that model forwards ran within the requested
   batch cap. Treat a recovered replay separately from a clean validation
   run, even if the client exits zero. Include the revision, effective
   settings, artifact paths, and whether the server is still running. Use
   [the JSONL analyzer](../../src/analyze_serving_diagnostics.py) for run
   summaries and [the Grafana skill](../esci-grafana-analysis/SKILL.md) when
   dashboard or Prometheus evidence is needed.

For comparisons, keep dataset, model, prompt, seeds, and replay inputs fixed.
Use the same warm-up protocol and record each measured arm separately.
With different banks, an equal seeded replay
limit gives equal sample sizes. Use matched query and prompt fingerprints
when measuring the effect on identical inputs.
