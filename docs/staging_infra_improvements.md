# Staging infrastructure improvements

The ESCI lab uses one T4 on `gpu-lab`. For now, keep the launchers and
the [staging validation skill](../skills/esci-staging-validation/SKILL.md).
Validate the running service when it already has the intended revision
and settings. When replacing it, stop the old load client before the server
so the client cannot reconnect and send traffic during validation.

## Validation

- **Local preflight** checks shell arguments and client behavior against a
  mock HTTP API. It can run without the GPU.
- **Staging smoke test** confirms that the intended checkpoint loads on
  the T4 and that a small fixed set of queries completes within a deadline
  with valid reranked results, finite scores, and no errors or reconnects.
  Check that diagnostics confirm model forwards within the configured
  batch cap and that `/metrics` responds.
- **Benchmark** compares latency, throughput, and ranking quality using
  fixed inputs and consistent warm-up. Save the revision, effective
  settings, and separate logs for each run.

## Next improvements

1. Add a smoke command that targets an already-running server, enforces a
   deadline, and saves a pass/fail result with logs. Keep restart separate.
2. Use a service manager if staging needs automatic recovery after a reboot
   or a process failure. Run the validation client as a separate job.
3. Add a CI gate when validation needs to run for every candidate revision.
   Pin the revision, serialize access to the T4, and retain run artifacts.
