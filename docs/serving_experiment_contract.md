# Serving experiment process contract

The [scenario example](../config/serving/batch_cap_sweep.yaml) defines
`commands.server` and `commands.client` as argument arrays. The runner
executes them directly from the repository root. Arms can override either
command and can override scalar `parameters` or `expected_startup` fields.
Use a foreground server process and a client that exits after one replay.
Launchers that wrap an executable should use `exec`.

## Command arguments

Server and client commands can substitute `{python}`, `{port}`,
`{base_url}`, `{arm_dir}`, `{scenario_dir}`, `{server_jsonl}`, and
named scenario parameters. `{DATA_DIR}` and `{MODEL_DIR}` refer to the
exported environment paths. Client commands additionally receive
`{queries_file}` and `{output_jsonl}`, with distinct paths for warm-up
and measurement. The runner records resolved commands in the arm manifest,
so pass credentials through the process environment rather than arguments.

The server needs to listen on the configured loopback port. The runner
uses `GET /queries` for readiness and workload selection. The endpoint
returns a `queries` array of strings or objects with a `query` string.
The runner supplies the client a JSON array in the exact order to replay.
The client's ranking protocol can vary as long as it still writes the
results below.

## Client results

The client writes one JSON object per request to `{output_jsonl}`.
A measured replay must exit zero and log one successful record per
query in file order. Example record:

```json
{"schema_version":1,"request_index":1,"start_offset_ms":0,"client_ms":7.2,"response":{"query":"desk lamp","mode":"reranked","candidate_count":2,"results":[{"product_id":"example","score":0.9}],"quality":{"ndcg@10":1.0}}}
```

- `request_index` starts at 1. Optional `replay` must be 1.
- `client_ms` is the duration of a request. Optional `start_offset_ms`
  is the start time from a monotonic replay clock, in milliseconds.
  With offsets, throughput uses the span from the first request starting
  to the last response completing. With no offsets, it uses client
  process wall time and the report records that difference.
- `candidate_count` counts scored products before the result cutoff.
  `results` preserves ranking order and contains product IDs and finite
  scores. Optional `quality` holds per-query metrics keyed by cutoff.

## Optional server diagnostics

A server can emit the existing [ESCI JSONL
schema](../src/serve_esci.py) to `{server_jsonl}`. It must write its
startup record before readiness and flush rerank records before returning
responses. Set `expected_startup` to require that log and check selected
fields. When both arms write server diagnostics, the report includes
paired server timings, batch and padding stats, and fingerprint-based
comparisons. With client logs alone, the report still compares workload,
throughput, latency, ranking order, and any client-visible quality metrics.

The optional `prefix_cache` rerank field contains `prefix_tokens`,
`reused_tokens`, `global_reused_tokens`, and `stage_ms` when the cache was
used. A missing or null cache field indicates a full-prompt forward.
`global_reused_tokens` is the additional reuse from the fixed startup
prefix and is included in `reused_tokens`. A missing
`global_reused_tokens` in older logs counts as zero.

`stage_ms` can include `request_copy` for copying the fixed state before
extension, `request_reset` for rewinding preallocated storage, `prefill` for computing the request prefix or its extension,
`prepare` for making batch copies or populating and rewinding reusable batch
buffers, and `continuation` for scoring.
Startup diagnostics and experiment reports also record
`global_prefix_tokens` and `global_prefix_prefill_ms` for the fixed
cache. `prefix_cache_capacity` records the per-layer preallocated token
capacity if enabled. `prefix_batch_cache_rows` records the configured row
capacity of reusable batch KV storage, or null for other modes. The batch
buffers are allocated on first use and kept for the model process. Those
startup measurements are available from logs only.

Startup `prefix_profile_every` records the sampling interval. When a
sampled rerank actually runs a prefill, `prefix_cache.prefill_profile`
contains `operator_ms` keyed by activity (`cpu`, and `cuda` on GPU) and
operator group (`concat`, `attention`, `matmul`, `other`). These are
sums of exclusive ATen operator times. CPU and GPU work can overlap.
`concat` includes every `aten::cat` in the prefill. The
`concat_calls` count is available in JSONL and reports. The Prometheus
histogram records operator times in seconds with the same groups. A
report with no profile records has zero profiled prefills. Profiler
overhead is included in end-to-end latency for sampled requests.

With `prefix_profile_trace_dir` configured, the sampled prefill also
contains `prefill_profile.detail`. Its `trace_file` is relative to that
directory. `operators` lists the ATen operator name, input shapes, calls,
and summed self CPU/CUDA milliseconds. `gpu_operations` and
`cuda_api_calls` give names, call counts, and summed event durations.
`gpu_span_ms` measures elapsed time between first and last GPU activity,
`gpu_active_ms` is the union of GPU kernel, copy, and memset intervals,
and `gpu_idle_ms` is the gap within that span. GPU times are null on
CPU-only traces. The report aggregates detailed operation counts and
durations across measured profiles by name. Detailed observations and
traces are available from JSONL, report, and files only. The existing
Grafana panel continues to show sampled prefill operator groups.

`input_tokens`, `padded_token_slots`, and the widths in `batch_shapes`
retain full-context units. Subtract `reused_tokens` from the token and
slot totals to obtain new input during the replay, including request
prefill. The one-time startup prefill falls outside that replay window.
