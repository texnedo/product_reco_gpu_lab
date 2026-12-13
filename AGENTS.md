# ESCI GPU lab

This repository trains and serves a Qwen reranker for Amazon ESCI shopping
queries. The serving lab loads labeled US-locale candidate pools at startup
and reranks one loaded query per request.

- [README.md](README.md) covers data preparation, training, serving, and monitoring.
- [src/train_esci.py](src/train_esci.py) runs training and offline evaluation.
- [src/serve_esci.py](src/serve_esci.py) exposes `/queries`, `/rank`, and
  `/metrics`. Shared encoding and ranking logic lives in
  [src/reranker_runtime.py](src/reranker_runtime.py) and [src/esci_core.py](src/esci_core.py).
- [src/serve_esci_load_simulator.py](src/serve_esci_load_simulator.py) replays
  seeded random samples from the query bank. [src/analyze_serving_diagnostics.py](src/analyze_serving_diagnostics.py)
  summarizes and compares server JSONL logs.
- Experiment configurations are under [config/experiments](config/experiments).
  Serving dependencies are in [environments/serve/requirements.txt](environments/serve/requirements.txt).

Use local syntax checks and synthetic data for changes that do not need CUDA.
Use the staging T4 for live inference checks. The existing `gpu-lab` SSH
alias supplies connection settings. For comparisons, keep the checkpoint,
prompt, and seeds fixed, and record the actual loaded count and replay size.

Use text-based visuals for lab explanations and analysis, including Markdown
tables, plain-text diagrams, and Mermaid flows. Use interactive visuals only
when explicitly requested.

For Grafana or Prometheus inference analysis, read the repo-local
[esci-grafana-analysis skill](skills/esci-grafana-analysis/SKILL.md).
For staging restarts and GPU smoke tests, use the
[esci-staging-validation skill](skills/esci-staging-validation/SKILL.md).

When adding or changing a serving metric, review the entire measurement path
in the same change. Update its [definition](src/serving_metrics.py) and
[observation points](src/serve_esci.py), the
[Grafana dashboard](config/grafana/esci-serving.json), and the
diagnostic JSONL and [experiment parser](src/analyze_serving_diagnostics.py)
for metrics used in run comparisons. Keep units, labels,
aggregation, and observation scope consistent. Check the client contract
and [runner documentation](docs/serving_experiment_contract.md) when a
metric changes a logged schema or report field. Verify a sample observation
and report, and document metrics that are available only from one source.
