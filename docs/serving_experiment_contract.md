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
`reused_tokens`, and `stage_ms` when the cache was used. Its absence or
null value indicates a full-prompt forward. `input_tokens`,
`padded_token_slots`, and the widths in `batch_shapes` retain full-context
units. Subtract `reused_tokens` from the totals to obtain new-token input
and tensor slot counts including the prefix prefill.
