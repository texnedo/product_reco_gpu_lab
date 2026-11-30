# ESCI inference scenario runner proposal

Status: draft for discussion.

## Goal

Compare inference settings on the same warm staging GPU process while scoring
the same queries, candidates, and prompts. The first experiment compares
batch-size caps of 16, 32, and 64. The same runner could later compare
length-aware batching and shared-prefix KV reuse.

## Request contract

Keep the existing `POST /rank` request with a single `query` field valid.
Allow experiments to send an optional batch-size override.

```json
{
  "query": "wireless headphones",
  "batch_size": 16
}
```

Resolve the effective batch size independently for each request and pass it
to the scoring loop. Requests that omit the override use the server default.
Make overrides opt-in at startup, for example with
`--max-request-batch-size 64`, and reject values outside the configured range.
Report the effective cap and the actual batch sizes in the response. A
37-candidate query would report `[16, 16, 5]` at cap 16 and `[32, 5]` at cap 32.

## Scenario runner

Extend the existing load simulator. Assign one experiment ID to a run and a
name such as `bs16`, `bs32`, or `bs64` to each scenario. Put both values in
the client JSONL output. Request headers can be added later if server log
correlation is needed. Keep run IDs out of Prometheus labels to avoid adding
new time series for every experiment.

1. Save the query list once and replay it in the same order. Start the
   server with a fixed `--seed` and omit `--random-seed` to hold candidate
   order stable. Keep the dataset, checkpoint, tokenizer, and prompt settings
   fixed across scenarios.
2. Warm up each setting and run each measured scenario in its own time window.
   Record the measurement start and end timestamps for Grafana. Repeat with
   the scenario order reversed if the differences are small.
3. Start with concurrency one to measure batch-size effects. Repeat at a
   fixed higher concurrency to measure throughput and queueing under load.
4. Report results on the full query mix and separately for queries with more
   than 16 or more than 32 candidates, where the respective caps can change
   the model forward sizes.

## Measurement

Record the query, candidate count, effective cap, actual batch sizes, client
latency, server inference time, and top-10 product IDs and scores in JSONL.
Summarize candidate pairs per second, client p95, and agreement with the
baseline top 10. Use the recorded time windows to compare GPU activity,
queue latency, and padding in Grafana.

The first milestone is a paired staging comparison that shows whether changing
the cap changes the batches the GPU sees and whether that affects throughput,
latency, or ranking.
