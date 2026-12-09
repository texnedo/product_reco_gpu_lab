# Local RTX 4090 base-reranker baseline

Measured on December 5, 2026 UTC, using source commit
`1395146bb19790296b37f1b4c8d0631b67349d40`. This is a local evaluation of the
**unmodified Qwen3-Reranker-0.6B**, followed by a short sequential serving
measurement. No LoRA training, Azure jobs, or application-behavior changes
were involved.

The contribution is a reproducible local reference, not a 4090-versus-T4
speedup claim or a new best-ranking checkpoint.

## Environment and inputs

| Item | Recorded value |
|---|---|
| GPU | NVIDIA GeForce RTX 4090, 24,564 MiB |
| Host | Native Windows 11, build 26300; not WSL |
| Driver | 610.88 |
| Python | 3.12.4 |
| PyTorch / CUDA runtime | 2.8.0+cu126 / 12.6 |
| Transformers / DuckDB | 4.57.0 / 1.4.0 |
| Model revision | `e61197ed45024b0ed8a2d74b80b4d909f1255473` |
| ESCI revision | `7916cdf6ab75a462e77f20ab40428a10923998d5` |
| Prepared US data | 1,818,825 examples; 1,215,854 products |

Model and dataset revisions match `config/assets.yaml`. The original dataset
parquet files and model weights were verified against their upstream Git LFS
SHA-256 values. Dataset preparation used the existing `infra/prepare_esci.py`.
The dataset and model are external inputs, not included in the repository.

The [aggregate JSON](results/rtx4090_local_baseline.json) contains input hashes,
resolved evaluation settings, timestamps, evidence-file hashes, and results.
The [dependency snapshot](results/rtx4090_local_baseline.requirements.txt)
records the installed environment. Follow the
[local setup and replay instructions](local_rtx4090_setup.md) to reproduce
the evaluation and bootstrap analysis.

## Evaluation protocol

Both variants used the same deterministic 1,000-query test pool with 20,255
candidate products. The existing evaluation code reserved 250 development
queries and evaluated only the disjoint **750-query holdout containing 15,268
candidate products**. No checkpoint was selected because this was evaluation
only.

The local manifests, query IDs, candidate counts, and ordered
`(query_id, product_id, gold_label)` rows were checked for equality. The only
resolved configuration differences were text cleaning and the descriptive
run name. Shared settings included:

- Seed 42 and `small_version=true`.
- The existing `esci_v1` instruction and `yes_logit - no_logit` score.
- FP16 model evaluation, 512-token maximum input, batch size 8, and zero
  DataLoader workers for the Windows run.
- The existing query-averaged NDCG, direct E/S relevance, and broad E/S/C
  relevance metrics at cutoff 10.

All prediction logits and scores were finite. Aggregate and per-query metrics
were independently recomputed from each prediction parquet file.

## Ranking results

| Metric | Local `none` | Local `basic_v1` | Archived base | Archived v6 |
|---|---:|---:|---:|---:|
| NDCG@10 | 0.824960 | 0.824386 | 0.825072 | 0.861641 |
| Direct Precision@10 | 0.839352 | 0.838285 | 0.839619 | 0.862285 |
| Direct Recall@10 | 0.612154 | 0.611305 | 0.612030 | 0.635127 |
| Broad Precision@10 | 0.886981 | 0.886981 | 0.887115 | 0.897781 |
| Broad Recall@10 | 0.604395 | 0.603664 | 0.604226 | 0.613674 |

Historical columns are copied from the
[experiment report's untouched 750-query table](esci_experiment_report.md#untouched-750-query-holdout).
The archived base did not use product-text cleaning. Local `none` is
0.000112 below its reported NDCG: a close numerical result, not a verified
bitwise or statistical reproduction.

Historical raw archives and the v6 weights were not available locally.
Consequently, historical query IDs were not independently matched, and no
paired local-versus-archive interval or hardware-quality attribution is
claimed. V6 uses different, fine-tuned weights; its advantage is not evidence
that a different GPU improves ranking quality.

### Controlled cleaning comparison

Differences below are **`basic_v1` minus `none`**. Intervals use 20,000
paired-query bootstrap resamples, NumPy seed 42, and percentile bounds
2.5/97.5. Each resample preserves all five metrics for each sampled query.

| Metric | Mean difference | Paired 95% interval |
|---|---:|---:|
| NDCG@10 | -0.000574 | [-0.003137, +0.002026] |
| Direct Precision@10 | -0.001067 | [-0.003200, +0.000933] |
| Direct Recall@10 | -0.000850 | [-0.003247, +0.001667] |
| Broad Precision@10 | 0.000000 | [-0.001867, +0.001733] |
| Broad Recall@10 | -0.000731 | [-0.002479, +0.000939] |

NDCG improved on 232 queries, worsened on 247, and tied on 271. All five
intervals contain zero. This sample therefore does **not** establish a
cleaning benefit or regression, and does not justify changing the project's
preprocessing default.

There was one inference pass per variant. These intervals describe query
sampling uncertainty, not repeated GPU-run variability, training seeds, or
hardware nondeterminism. They are per-metric intervals, not a simultaneous
five-metric confidence statement.

## Evaluation execution footprint

| Variant | Execution wall time (s) | Peak PyTorch allocated (GiB) | Peak PyTorch reserved (GiB) |
|---|---:|---:|---:|
| `none` | 113.293 | 1.611 | 1.701 |
| `basic_v1` | 111.922 | 1.611 | 1.701 |

Wall time includes trainer imports, data/model loading, evaluation, and
artifact writes after the wrapper's CUDA initialization. Peak values came
from `torch.cuda.max_memory_allocated()` and `max_memory_reserved()` after
resetting their counters before trainer execution and synchronizing at exit.
They exclude driver/context allocations and other processes, so they are not
total device-memory requirements. These single-run durations do not establish
a preprocessing speed difference.

## Sequential HTTP serving check

The existing FastAPI server used the base model, `basic_v1`, a 512-token cap,
batch size 8, top-k 10, fixed seed 42, and one model-owning process. JSONL
diagnostics were enabled. After one explicit warm-up request, the existing
load simulator sent one request per loaded query:

| Measurement | Recorded value |
|---|---:|
| Queries / successes / failures | 20 / 20 / 0 |
| Candidate products scored | 366 |
| Measured client loop duration (s) | 2.864 |
| Queries/s / candidate pairs/s | 6.982 / 127.776 |
| Mean client / server / inference latency (ms) | 143.057 / 127.255 / 118.676 |
| Client p50 / p95 latency (ms) | 117.451 / 327.766 |

Percentiles use the simulator's nearest-rank method. Client loop duration
and rates are retained at the simulator log's three-decimal precision.
The separate warm-up is excluded; the simulator's additional
"warm_client_mean_ms" statistic, which drops the first measured request, is
not substituted for the all-request mean above.

This is a short, concurrency-one smoke benchmark with varying candidate
counts, not a sustained-load or saturation result. Serving samples query
strings independently from the evaluation query-ID pool; its small-sample
quality must not be mixed with holdout metrics. No matched T4 serving
measurement was taken.

## Validation and contribution boundary

The CUDA matrix-operation check, `pip check`, and all 30 existing repository
unit tests passed. All 20 API responses were checked for successful reranking,
descending scores, contiguous ranks, and expected result counts. The
Prometheus endpoint responded. The temporary server was stopped afterward.

Only documentation, a dependency snapshot, and aggregate JSON are included
in this contribution. Raw predictions, query text, product titles, logs,
weights, datasets, and the virtual environment remain in Git-ignored local
folders. Next useful experiments are repeated measurements and controlled
batch-size comparisons, not extrapolating maximum capacity from this sample.
