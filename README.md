# Product reranker GPU lab

An end-to-end Azure ML lab for fine-tuning, evaluating, serving, and optimizing
Qwen3-Reranker-0.6B on the Amazon ESCI shopping-query dataset. The detailed
scope is in [docs/project_spec.md](docs/project_spec.md).

## Current serving milestone

**Batch size 4 with length-aware batching and dynamic prefix caching** is
the highest-throughput setting measured for the sequential ESCI workload on
the staging Tesla T4. Batch 8 recorded a slightly lower p95 in the cached
sweep, while batch 4 sustained more throughput with less VRAM.

The confirmation run replayed the same 128 queries per arm, with 10 warm-up
requests excluded. At batch size 4, it measured cache off, on, on, then off.
Both passes used identical encoded prompts and length-aware batching.

| Setup | Requests/s | Client p95 | Sampled peak VRAM | NDCG@10 |
|---|---:|---:|---:|---:|
| Batch 1, cache off | 1.394 | 1.462 s | 1,323 MiB | 0.85635 |
| Batch 2, cache off | 1.389 | 1.545 s | 1,323 MiB | 0.85675 |
| Batch 4, cache off | 1.360–1.394 | 1.528–1.554 s | 1,373 MiB | 0.85669 |
| **Batch 4, dynamic cache** | **1.733–1.739** | **1.233–1.235 s** | **1,707 MiB** | **0.85661** |

At the same batch size, caching raised throughput by **24.8–27.4%** and
lowered client p95 by **295–319 ms**. It skipped 37.5% of logical input token
positions and used 334 MiB more sampled peak VRAM. Mean NDCG@10 fell by
0.00009, and top-10 membership changed on 6 of 128 queries in both paired
passes. These measurements cover the fixed sequential workload.
[Matched results](benchmarks/serving/t4/milestone-batch4/results.json)

With `DATA_DIR` and `MODEL_DIR` set, launch that configuration with:

```bash
BATCH_SIZE=4 ./scripts/run_server.sh --batch-order length --prefix-cache dynamic
```

The [T4 benchmark archive](benchmarks/serving/t4/README.md) contains the
replayable YAML, fixed query list, and result JSON for the batch-cap,
length-grouping, and prefix-cache studies.

## Bootstrap the training inputs

The bootstrap registers immutable, versioned AML assets for the prepared ESCI
dataset and the Qwen checkpoint. The default local layout is:

```text
parent/
├── product_reco_gpu_lab/
└── ext_repos/
    ├── esci-data/
    └── Qwen3-Reranker-0.6B/
```

No machine-specific path is committed. For another layout, set
`ESCI_DATA_PATH` and `QWEN_MODEL_PATH` or pass the corresponding CLI options.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements-bootstrap.txt

cp .aml.env.example local.aml.env
# Edit local.aml.env, then:
source local.aml.env

# Prepare US-English parquet files and inspect the exact upload set.
python infra/bootstrap_assets.py --dry-run

# Prepare (if needed), upload, and register both assets.
python infra/bootstrap_assets.py
```

The command is idempotent. If an asset version already exists, its recorded
content fingerprint is checked and the upload is skipped. If the same name and
version points to different local content, the command stops and requires a new
version in `config/assets.yaml`.

The resulting training input references are:

```text
azureml:esci-ranking:1
azureml:qwen3-reranker-0-6b:1
```

`infra/prepare_esci.py` can also be run independently. It filters both source
parquet files by `product_locale == "us"`, writes them to
`artifacts/esci/v1`, and records source hashes and row counts in
`dataset_info.json`. Generated artifacts and local AML environment files are
ignored by Git.

To create a new immutable dataset revision, change both `version` and
`prepared_path` in `config/assets.yaml`; never reuse a registered version for
different content.

## Run ESCI reranker experiments

The versioned instruction is stored in `config/prompts/esci_v1.txt`. The job
keeps Qwen3-Reranker's native `yes`/`no` output and defines the product ranking
score as `yes_logit - no_logit`. It applies LoRA to the transformer and trains
same-query product pairs with RankNet under the order `E > S > C > I`.
Same-label pairs are not constrained because ESCI provides no ordering within
a label.

Experiment and learning settings live in versioned YAML files under
`config/experiments/`. All six configs reproduce completed runs; v6 is the
current fixed-budget query-breadth incumbent:

| Config | Sampler | Purpose |
|---|---|---|
| `esci_v1_12_pairs.yaml` | per-query round robin, 12 pairs | strong broad-relevance incumbent |
| `esci_v2_24_pairs.yaml` | per-query round robin, 24 pairs | more updates; worse held-out ranking |
| `esci_v3_balanced.yaml` | 50% round robin + 50% globally type-balanced | tied overall; stronger rare boundaries |
| `esci_v4_q10k_p12.yaml` | per-query round robin, 12 pairs, 10,000 queries | broader run, basic text cleaning, best-checkpoint selection |
| `esci_v5_lr1e4.yaml` | same as v4, learning rate `1e-4` | disjoint dev/holdout and controlled lower-rate test |
| `esci_v6_q20k_p6.yaml` | per-query round robin, 6 pairs, 20,000 queries | same pair budget across twice as many queries; best holdout metrics |

See [`docs/esci_experiment_report.md`](docs/esci_experiment_report.md) for the
aggregate, paired-query, holdout, label-boundary, and training-trajectory
comparison of the base model and all six LoRA runs.

Reproduce v6 after both input assets are registered. The experiment config is
required explicitly so changing or adding configs cannot silently alter a run:

```bash
source local.aml.env
python jobs/submit_train_esci.py \
    --config config/experiments/esci_v6_q20k_p6.yaml
```

The generated AML display name exposes the important resolved values:

```text
qwen-esci-v6-q20k-rr-p6-e1-b4-ga8-lr1e-4-r16-s42-clean1-dev250-h750
```

Here `q20k` records query breadth, `rr` is round-robin sampling, `p6` is the
per-query pair budget, `b4/ga8` are batch and gradient accumulation, and the
remaining segments record epochs, learning rate, LoRA rank, and seed. Azure
ML's experiment name remains the stable `qwen-esci-reranker` group. `clean1`
means the versioned `basic_v1` product-text cleanup is enabled. It decodes HTML
entities, removes tags and script/style blocks, normalizes whitespace, and
preserves repeated sentences before token truncation. It does not remove
stopwords, cap or reorder fields, so the 512-token budget and existing
serializer priority remain unchanged. Override
only the run display with `--display-name` when necessary.
`dev250-h750` makes the leakage-free evaluation protocol explicit: 250 stable
queries select the checkpoint and a disjoint 750-query holdout supplies final
metrics and predictions.

CLI learning options remain available as explicit overrides, but their
defaults are `None`, so choosing a YAML never silently inherits old CLI
defaults. Prefer copying a YAML for durable experiments:

```bash
python jobs/submit_train_esci.py \
    --config config/experiments/esci_v5_lr1e4.yaml \
    --learning-rate 0.00005
```

Validate the resolved name and trainer command without contacting Azure:

```bash
python jobs/submit_train_esci.py \
    --config config/experiments/esci_v5_lr1e4.yaml \
    --dry-run
```

Before comparing training variants, record the untouched Qwen baseline on the
same test-query sample and with the same prompt and scoring code:

```bash
python jobs/submit_train_esci.py \
    --config config/experiments/esci_v5_lr1e4.yaml \
    --eval-only
```

This mode does not load the train split, create LoRA adapters or optimizer
state, write checkpoints, or export a model. Its only AML output is
`evaluation`, and its generated display name identifies the selected config as
a base-model evaluation.
`metrics.json` identifies it with `run_mode: base_model_evaluation` and
`model_variant: unmodified_base_model`, so it cannot be mistaken for a
zero-epoch training run. It uses the same deterministic 250/750 split as
training and reports only the untouched 750-query holdout as final ranking.

The balanced config keeps the successful v1 budget: 59,982 unique pairs and
1,875 optimizer steps on the current 5,000-query selection. Half of the sample
uses the existing within-query round robin. The other half is divided globally
across all six label boundaries, with a per-query/type cap to prevent a few
queries from dominating. On the current data this changes the pair mix from
48.5% `E>S` and 2.9% `C>I` to approximately 32.5% and 9.8%, respectively,
without changing the total training or optimizer-step counts.

V5 selects 119,959 pairs from 10,000 queries and performs 3,749 optimizer
steps. A stable 250-query subset of the 1,000 evaluation queries is scored at
step zero, every 625 optimizer steps, and the final step. Development NDCG@10
is logged to MLflow. Whenever it improves, the job writes a complete best
checkpoint containing LoRA, optimizer, scheduler, GradScaler, RNG, and exact
progress state. At the end, the trainer reloads this best adapter before the
disjoint 750-query final evaluation and merged-model export.

V6 keeps that evaluation/checkpoint protocol and the same effective compute
budget, but spreads 120,000 pairs across 20,000 queries at p6. Its selected
step-2,500 checkpoint reaches 0.861641 NDCG@10 on the untouched holdout,
versus 0.854425 for v5. The paired v6-minus-v5 interval is
[+0.001716, +0.012530]; see the experiment report for the complete metric and
boundary analysis.

The submission script creates the immutable `qwen-esci-training:1` environment
from `environments/train/` the first time it runs. The job consumes:

```text
azureml:esci-ranking:1
azureml:qwen3-reranker-0-6b:1
```

The training mode emits three AML outputs:

- `trained_model`: the LoRA adapter and a merged, self-contained model;
- `evaluation`: 750-query holdout aggregate/per-query metrics, product scores,
  and `evaluation_split.json` listing both disjoint query-ID sets;
- `checkpoints`: durable LoRA, optimizer, scheduler, GradScaler, RNG, epoch,
  and batch state used both for preemption recovery and best-model selection.

`checkpoints` is an AML `rw_mount`, so completed checkpoints reach datastore
storage while the process is still running. The trainer saves every 25
optimizer updates by default and at every epoch boundary, retaining the newest
three complete checkpoints. An automatic retry
of the same AML job scans this output, ignores any checkpoint interrupted
before its `COMPLETE` marker, and resumes from the most advanced valid one.
Change the recovery window with `--checkpoint-every-steps`; smaller values
redo less work after eviction but write the adapter and optimizer state more
often. A separately submitted new AML job receives a new output location and
does not automatically inherit checkpoints from an older job.

Recovery directories and the best-model directory are independent. The newest
three `checkpoint-*` directories rotate for resume, while one
`best-checkpoint-*` directory is retained regardless of its age. Resume loads
the newest recovery state and also remembers the best development score found
before preemption. `evaluation/metrics.json` records the complete development
curve and selected step; the model artifact also contains
`model_selection.json`.

NDCG uses graded relevance `E=3, S=2, C=1, I=0`. Direct Precision@10 and
Recall@10 treat `E` and `S` as relevant; broad Precision@10 and Recall@10 also
count `C`. Metrics are first calculated per query and then averaged. Queries
with no relevant candidates remain in precision, but are excluded from recall
and NDCG averages where the denominator is zero. The prediction artifact logs
both logits, the ranking score, and `sigmoid(score)` as an explicitly
uncalibrated diagnostic.

Each result also records the YAML filename and SHA-256, generated display name,
resolved sampler and learning parameters, and realized pair-type counts. The
model output contains the original YAML as `experiment_config_source.yaml`;
`training_metadata.json` records the effective values after any CLI overrides.

## Run the minimal serving prototype

On staging, launch the lab with the existing `.venv`. In the server terminal,
set the dataset and model directories, then start serving.

```bash
export DATA_DIR="$HOME/esci-data/shopping_queries_dataset"
export MODEL_DIR="$HOME/models/path-to-export/trained_model/merged"
./scripts/run_server.sh
```

Once the server is ready, start the load generator in a second terminal.

```bash
./scripts/run_client.sh
```

Both launchers run `git pull --ff-only` before starting. Set `GIT_PULL=0`
to use the current checkout. The server defaults to 10,000 requested queries,
batch size 16, and seed 10. Override those with `QUERY_COUNT`, `BATCH_SIZE`,
and `SEED`. The client defaults to localhost port 8000, seed 10, and a full
replay. Set `BASE_URL`, `SEED`, or `QUERY_LIMIT` to change those settings.
Both write a fresh JSONL file under `artifacts/serving/` by default. Set
`LOG_FILE` for the server or `OUTPUT_JSONL` for the client to choose a path.
Extra arguments are passed to the underlying Python command. Relative paths
are resolved from the repository root.

Install `environments/serve/requirements.txt`, then point the server at the
downloaded `trained_model/merged` directory and prepared ESCI asset:

```bash
python src/serve_esci.py \
  --model-dir artifacts/models/qwen-esci-v6/merged \
  --data-dir artifacts/esci/v1 \
  --query-count 20 \
  --top-k 10
```

For dataset and API debugging before model weights are available, omit
`--model-dir`:

```bash
python src/serve_esci.py \
  --data-dir artifacts/esci/v1 \
  --query-count 20
```

In this mode, `/rank` returns the complete shuffled candidate group with
`mode: "candidates_only"`, no `rank` or `score`, and zero inference time. With
a model loaded it returns `mode: "reranked"` and applies `--top-k`.

The server deterministically samples complete query groups at startup and
shuffles their candidates before scoring. List the exact queries currently in
memory:

```bash
curl http://127.0.0.1:8000/queries
```

Pass `--random-seed` to generate a random startup query sample and reshuffle a
fresh copy of that query's complete candidate group on every `/rank` request.
Each response includes `candidate_seed`, which is also written to the server
and load-simulator logs. Without the flag, `--seed` keeps both query selection
and candidate order fixed across requests.

Then rerank one of those query strings:

```bash
curl -X POST http://127.0.0.1:8000/rank \
  -H 'Content-Type: application/json' \
  -d '{"query":"replace with a query returned by /queries"}'
```

The response reports shuffled input positions, model scores, ESCI labels for
lab inspection, and queue, preprocessing, GPU inference, and total latency.
Run one Uvicorn worker because each worker would allocate another model copy.
`--model-dir` may point either at `trained_model` or directly at its `merged`
child. The server validates that the merged folder contains `config.json`,
`model.safetensors`, `tokenizer.json`, and `tokenizer_config.json`; the LoRA
`adapter` folder alone is not a self-contained serving artifact.

The server samples queries and their candidates from the ESCI US locale
(`product_locale = 'us'`), matching the training data preparation.

Replay a seeded random order of queries loaded by the service with the
sequential load simulator:

```bash
python src/serve_esci_load_simulator.py \
  --base-url http://127.0.0.1:8000 \
  --seed 42 \
  --output-jsonl artifacts/serving/load_run.jsonl
```

It fetches `GET /queries`, shuffles the available list without replacement,
and calls `POST /rank` once per selected query. Use `--query-limit N` to
compare equal-sized random samples. Omit it to replay the entire bank.
The same seed and bank reproduce the replay order. Different banks can
produce different samples even with the same replay seed.

If the server is unavailable, the simulator pauses ranking and polls
`GET /queries` every five seconds by default. Set
`--reconnect-interval-seconds` to change the delay between probes. On
recovery it starts a fresh seeded replay of the returned bank. The same
JSONL file retains earlier results, with a `replay` number to identify
each pass. A completed replay still exits normally.

The simulator logs client wall
time plus server total/inference time, and reports query and candidate
throughput with latency summaries. The optional JSONL file retains each full
response for later analysis. This first version is intentionally sequential;
it measures one-request-at-a-time behavior rather than concurrent saturation.

Set `--batch-order length` to group similarly sized encoded prompts when a
query spans multiple model batches and grouping reduces padded slots. Scores
are mapped back to the original
candidate order before ranking. The default `--batch-order candidate`
replays the original batching strategy. Both modes use the same encoded
prompts, and the selected order is recorded at startup.

Set `--prefix-cache dynamic` to prefill the exact token prefix shared by a
request's candidates and score only the continuations. Each scoring batch
gets its own copy of the cached state. Single-candidate requests and requests
without a shared prefix use the full-prompt forward. The default is `off`.

`--prefix-cache two-level` additionally prefills the fixed instructions
once at startup. Each request extends that cache through the shared
candidate prefix. Single-candidate requests reuse the fixed cache directly.
The startup log records the fixed prefix length and prefill time.

`--prefix-cache two-level-preallocated` stores the fixed KV prefix in
capacity-sized buffers allocated at startup. Requests rewind to the fixed
prefix length and write query KV values into the remaining positions.
Attention sees only the valid token range. Each scoring batch gets a private
dynamic copy of that range. The startup log records the buffer capacity.

`--prefix-cache two-level-preallocated-batch` also reserves reusable KV
storage for the configured candidate batch cap. The first batch allocates the
workspace and populates the fixed prefix. Each subsequent request copies
its query extension into those rows once. Between batches the server rewinds
the visible KV length and selects the active rows, so the model writes each
product continuation into the same buffers. The startup log records the
configured batch cache row capacity.

Set `--prefix-profile-every 20` with an enabled cache mode to profile every
twentieth rerank that lands on a request with a prefix prefill. The **Sampled
prefix prefill operator time** panel shows CPU and CUDA self time for
concatenation, attention, matrix multiplication, and other ATen operations.
Cache cloning is timed separately in the **Prefix cache stage latency per
request** panel. Run profiling separately from throughput benchmarks because
collecting a trace adds request latency. The default interval of `0` disables
profiling.

For detailed profiling, also pass `--prefix-profile-trace-dir artifacts/prefix-traces`.
Each sampled prefill writes a Chrome Trace JSON with operator shapes, stacks,
CUDA API calls, GPU activity, and memory events. Diagnostic JSONL records the
trace filename, operator counts and times by input shape, GPU activity and
internal idle gaps. The report aggregates operators by name and summarizes
the timing across detailed samples. Keep the trace directory with the run
artifacts. Use a short replay for detailed profiling.

## Monitor ESCI serving

Install the updated `environments/serve/requirements.txt` on staging and
launch `src/serve_esci.py` with the existing arguments. The staging
Prometheus job `esci-serving` scrapes `localhost:8000/metrics` by default.
Import [the ESCI Serving dashboard](config/grafana/esci-serving.json) into
Grafana and select the staging Prometheus data source. Set the source's scrape
interval to 2 seconds so Grafana can calculate `$__rate_interval`.

On staging, check `curl -fsS http://localhost:8000/metrics` and confirm that
`up{job="esci-serving"}` is 1. Send a sampled query from `/queries` to
`POST /rank` and verify that request, pair, token, and batch totals advance.
Use concurrent requests to check model lock contention. After the requests
finish, both concurrency gauges should return to zero. A two-second scrape
can miss brief gauge changes, so use the queue histogram to verify short waits.

The request counter and latency include validation errors and missing queries.
Candidate pairs count selected products, including in candidates-only mode.
Prompt-encoding latency includes document construction. Prompt tokens exclude
padding and are counted per submitted batch, including any partial final batch.
The dashboard shows p50 and p95 padding fraction per batch and the overall
padding fraction weighted by token slots. Full prompt length is measured once
per scored product after truncation and before padding. Shared-prefix length
counts identical leading token IDs across all prompts in each batch and
across each full request. Single-product batches and requests are excluded
from the prefix distribution because there is no second prompt to share with.
The model batches per request panel shows the share of completed reranks
that used one, two, or three or more model batches. Each request contributes
one observation. Candidates-only responses and failed reranks are excluded.
The candidates per request panel shows the candidate pool size before ranking
or the top-k cutoff. It includes all requests that match a sampled query,
including candidates-only requests.
Batch forward latency includes copying scores to the CPU, which waits for
CUDA to finish. Queue depth counts threads waiting for the model lock and
running counts the lock holder. Time spent waiting for a FastAPI worker thread
is included only in overall request latency.

Reranked responses include a `quality` object at the configured `--top-k`
(default 10). NDCG rewards ESCI label order E > S > C > I near the top of
the results. Direct precision and recall treat Exact and Substitute as
relevant. Broad precision and recall also include Complement. Recall uses
all labeled candidates for that query as its denominator, so it measures
what survives the reranker's cutoff within the simulated candidate set.
Undefined scores are `null` and produce no histogram observation. If any
candidate lacks a valid ESCI label, the entire `quality` value is `null`.
Candidates-only responses omit `quality`.

Grafana shows the mean per-request quality over the selected rate window.
Repeated queries contribute once per request. Prometheus series are grouped
by metric and cutoff, with per-query values available in the API response
and the load simulator's JSONL output.

### Capture server diagnostics for a query-bank comparison

Add `--diagnostics-jsonl artifacts/serving/bank-1000.jsonl` to the server
launch and use a separate path for the 10,000-query run. The server appends a
startup record and one record per completed rerank. Filter by `run_id` if
the same file contains multiple launches. Failed HTTP requests produce a
status-only record. Candidates-only mode emits the startup record.

Pair reranks on `query_key` and compare the candidate pool, candidate order,
and encoded prompt fingerprints. The records contain raw query variants,
batch shapes as `[rows, padded_width]`, input tokens, total padded slots,
top-k scores, recall ceilings, and server timings. A prompt at the token
limit may have been truncated or may have fit exactly. Keep the startup
seed and candidate order fixed for paired runs.

Analyze one log on its own or pass both logs to compare them.

```bash
python src/analyze_serving_diagnostics.py artifacts/serving/bank-1000.jsonl
python src/analyze_serving_diagnostics.py \
  artifacts/serving/bank-1000.jsonl artifacts/serving/bank-10000.jsonl \
  > artifacts/serving/bank-comparison.json
```

The analyzer uses the latest startup in each file by default. Select an
earlier launch with `--left-run-id` or `--right-run-id`. The comparison
pairs the first completed rerank for each query key in each log. An
observed-only query may still be present in the other bank if that run
has yet to reach it.

### Run a sequential inference experiment

On staging, install the updated serving requirements and set `DATA_DIR`
and `MODEL_DIR`. With the serving port free, run:

```bash
./.venv/bin/python src/run_serving_experiment.py config/serving/batch_cap_sweep.yaml
```

The example runs three full-bank replays. Use a smaller
`parameters.query_count` for a short check. Each arm can override the
shared parameters and the server or client command. The runner executes
the configured argument arrays from the current checkout and exits if it
finds another service on the port.

By default the runner shuffles and replays every query the arm actually
loaded, which may be fewer than `query_count`. To reuse an explicit workload,
set `workload.queries_file` to a file containing a JSON array of distinct
query strings. That path is relative to the scenario file. Relative
`DATA_DIR` and `MODEL_DIR` paths are resolved from the invocation directory.
A saved list is replayed in its original order, and every query must exist in
each arm's bank. Warm-up replays the first `warmup_count` queries before
measuring the whole list. Set it to zero to skip warm-up.

The runner prints the results directory under `artifacts/serving/experiments`.
Each arm has a manifest, its replay list, and separate client and server logs.
The root `report.json` contains per-arm summaries and comparisons against
the named baseline. Client results are required and server diagnostics add
batch, padding, and paired inference statistics when provided. Warm-up
records are excluded. A failed or interrupted arm keeps its logs and is
marked incomplete. See the [process contract](docs/serving_experiment_contract.md)
for plugging in another server or client implementation.

For a cache comparison, use the sample commands and set both arms to the
same batch cap, order, and workload. Override `prefix_cache` per arm:

```yaml
baseline: request-prefix
arms:
  - name: request-prefix
    parameters: {batch_size: 4, batch_order: length, prefix_cache: dynamic}
  - name: two-level
    parameters: {batch_size: 4, batch_order: length, prefix_cache: two-level}
```

The server measures total reuse and the extra token positions skipped by the
fixed prefix. Request stage timings cover copying the fixed cache, prefilling
the request prefix, preparing batch copies, and scoring continuations. Request
stage times use CUDA events on GPU and wall time on CPU. The startup prefill
uses wall time. Input-token totals, padding fractions, and logged batch widths
describe the full prompt context. The report also shows new tokens and slots
submitted for computation during the replay, including request prefill.

To profile experiment arms, append `--prefix-profile-every` and
`{prefix_profile_every}` to the server command and pass the same positive
interval in both arms. Reports summarize the number of profiled prefills,
operator timings, and concatenation calls from JSONL.

Diagnostic writes add CPU and file I/O work to the request. Keep diagnostics
enabled for both runs in a comparison. The file contains query text and
product IDs.

## Review a completed run

[`notebooks/qwen_esci_v1_run_review.ipynb`](notebooks/qwen_esci_v1_run_review.ipynb)
contains the executed analysis of the first LoRA run. It reports aggregate and
query-level ordering metrics, joins predictions to product text, shows strong
`E > S > C > I` examples, surfaces the largest score/label inversions, and
provides a manual annotation-review sheet. By default it reads the archived
first run from `run_results/`; set `ESCI_RUN_ARCHIVE` or `ESCI_DATA_PATH` when
using another artifact or dataset location.
