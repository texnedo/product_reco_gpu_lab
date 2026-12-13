---
name: esci-grafana-analysis
description: Read ESCI inference data from Grafana panel exports or staging Prometheus and interpret throughput, latency, GPU activity, padding, batch sizes, and ranking quality. Use for ESCI serving runs or comparisons between experiment arms.
---

# Analyze ESCI serving metrics

Use the repository's [Grafana dashboard](../../config/grafana/esci-serving.json)
as the source for panel names and PromQL. The ESCI series use
`job="esci-serving"`. The staging configuration discussed for this lab
scrapes the app at `localhost:8000/metrics` every 2 seconds. Grafana's query
step and rate window can be larger than that scrape interval.

## Read the observations

- **Grafana export.** Use the panel inspector's **Data** or **JSON** tab for
  values and its **Query** tab for the request. In JSON containing `series`,
  pair each frame's time field with its value field by index. Identify the
  series using labels, legend, or refId. Read the executed PromQL, step, and
  rate window from the export when present. Times in the time field are
  Unix milliseconds. Keep nulls and NaNs as missing observations.
  [Grafana panel inspector](https://grafana.com/docs/grafana/latest/visualizations/panels-visualizations/panel-inspector/)
- **Live staging.** Use the existing `gpu-lab` SSH alias with its configured
  options when remote access is authorized. Query staging Prometheus on its
  loopback address for historical data. Check `up{job="esci-serving"}` if
  series are missing. For a range, use explicit UTC bounds and a step suited
  to the run. For example, replace the two timestamps with the measured window.

  ```bash
  ssh gpu-lab 'curl -fsSG http://localhost:9090/api/v1/query_range \
    --data-urlencode "query=sum(rate(esci_requests_total{job=\"esci-serving\"}[1m]))" \
    --data-urlencode "start=2026-12-06T19:24:00Z" \
    --data-urlencode "end=2026-12-06T19:28:00Z" \
    --data-urlencode "step=15s"'
  ```

  Inspect the response status as well as the data. Prometheus range API
  timestamps are Unix seconds. [Prometheus HTTP API](https://prometheus.io/docs/prometheus/latest/querying/api/)

## Interpret and compare

- Record each arm's actual run window and number of completed requests. The
  request counter includes failed `POST /rank` attempts. Success throughput
  is better derived from completed reranks and client outcomes. Compare
  candidate pairs/s and tokens/s alongside requests/s, request latency, and
  model-lock wait to account for differences in work per request.
- Model batch size describes one forward. Batches per request and candidates
  per request describe query workload. Histogram quantiles are bucket
  estimates. Overall padding is weighted by token slots, while median
  per-batch padding weights each batch equally. Prefix length measures shared
  token IDs and can estimate an opportunity for KV reuse.
- Ranking quality panels show rolling per-request means by metric and cutoff.
  Use raw observations for whole-run means. Keep the cutoff fixed, check the
  number of eligible observations, and compare recall with its ceiling.
  Overlapping Grafana windows can substantially reuse the same observations.
- For query-bank comparisons, use equal-sized seeded random replays to
  describe each bank's workload and matched queries with identical candidate
  and encoded prompt fingerprints to isolate changes on the same inputs.
  Check candidate counts, multi-batch share, and token load before attributing
  latency changes to bank memory. A partial ordered replay can skew the mix.

When available, run [the JSONL analyzer](../../src/analyze_serving_diagnostics.py)
with one diagnostic log for a summary or both paths for fingerprint-based
pairing. [Capture and analysis instructions](../../README.md#capture-server-diagnostics-for-a-query-bank-comparison)
