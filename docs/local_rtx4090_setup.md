# Replay the RTX 4090 baseline locally

These commands use PowerShell from the repository root on Windows, Python
3.12, an NVIDIA CUDA-capable driver, and an isolated virtual environment.
The measured host used Python 3.12.4 and driver 610.88. No Azure credentials,
asset registration, or job submission are needed.

Allow space for the raw/prepared dataset, approximately 1.2 GB of model
weights, and the CUDA PyTorch installation. Do not copy the large inputs
into Git. The existing `.gitignore` excludes `artifacts/` and `.venv/`.
See the [results and limitations](local_rtx4090_baseline.md) before comparing
these measurements with another machine.

## 1. Create the environment

Install CUDA PyTorch first, then the captured dependency snapshot. Nothing
is installed into the global Python environment:

```powershell
python -m venv .venv
if ($LASTEXITCODE -ne 0) { throw "Virtual environment creation failed" }
$python = (Resolve-Path .venv\Scripts\python.exe).Path
& $python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cu126
if ($LASTEXITCODE -ne 0) { throw "CUDA PyTorch installation failed" }
& $python -m pip install -r docs\results\rtx4090_local_baseline.requirements.txt
if ($LASTEXITCODE -ne 0) { throw "Project dependency installation failed" }
& $python -m pip check
if ($LASTEXITCODE -ne 0) { throw "Dependency validation failed" }
& $python -c "import torch; assert torch.cuda.is_available(); print(torch.__version__, torch.version.cuda, torch.cuda.get_device_name(0)); x=torch.ones((1024,1024),device='cuda'); assert float((x@x)[0,0]) == 1024.0"
if ($LASTEXITCODE -ne 0) { throw "CUDA execution check failed" }
```

The snapshot records the measured Windows environment, not a cross-platform
lockfile or a proposed update to the project's dependency requirements.
It preserves the repository's Transformers 4.57.0 pin; pip can warn that
this upstream release was yanked for packaging issues. Installation and
runtime checks succeeded in the recorded environment.

## 2. Download and verify the external inputs

The following reuses existing files, checks the dataset and weight hashes,
and does not clone Azure resources. The dataset source is
[amazon-science/esci-data](https://github.com/amazon-science/esci-data);
respect its Apache-2.0 license and upstream notices when redistributing data.
Model files come from
[Qwen/Qwen3-Reranker-0.6B](https://huggingface.co/Qwen/Qwen3-Reranker-0.6B).

```powershell
$ErrorActionPreference = "Stop"
$dataRevision = "7916cdf6ab75a462e77f20ab40428a10923998d5"
$rawData = "artifacts\inputs\esci"
New-Item -ItemType Directory -Path $rawData -Force | Out-Null
$dataHashes = @{
    "shopping_queries_dataset_examples.parquet" = "4a735b693b4a424a6fc67f5be6e4c811495c488bbf66d02a602d308b2744263a"
    "shopping_queries_dataset_products.parquet" = "25124442d064d64b26f74082d6fa09438d679efc0c183cf28d19064a2b65a265"
}
foreach ($name in $dataHashes.Keys) {
    $target = Join-Path $rawData $name
    if (-not (Test-Path -LiteralPath $target)) {
        $url = "https://media.githubusercontent.com/media/amazon-science/esci-data/$dataRevision/shopping_queries_dataset/$name"
        curl.exe --location --fail --retry 3 --output $target $url
        if ($LASTEXITCODE -ne 0) { throw "Dataset download failed: $name" }
    }
    if ((Get-FileHash -LiteralPath $target -Algorithm SHA256).Hash -ne $dataHashes[$name]) {
        throw "Dataset checksum mismatch: $name"
    }
}

$modelRevision = "e61197ed45024b0ed8a2d74b80b4d909f1255473"
$modelDir = "artifacts\models\qwen3-reranker-0.6b"
New-Item -ItemType Directory -Path $modelDir -Force | Out-Null
$modelFiles = @(
    "config.json", "tokenizer_config.json", "tokenizer.json",
    "vocab.json", "merges.txt", "generation_config.json",
    "chat_template.jinja", "model.safetensors"
)
foreach ($name in $modelFiles) {
    $target = Join-Path $modelDir $name
    if (-not (Test-Path -LiteralPath $target)) {
        $url = "https://huggingface.co/Qwen/Qwen3-Reranker-0.6B/resolve/$modelRevision/${name}?download=true"
        curl.exe --location --fail --retry 3 --output $target $url
        if ($LASTEXITCODE -ne 0) { throw "Model download failed: $name" }
    }
}
$weightsHash = "27cd75a405b9c1b46b59abfd88aaa209e6fed2a1972cde9b70e7659537c5e65b"
if ((Get-FileHash -LiteralPath (Join-Path $modelDir "model.safetensors")).Hash -ne $weightsHash) {
    throw "Model weight checksum mismatch"
}
```

A failed or partial existing download causes a checksum failure rather than
being accepted. Inspect and replace only that failed input before retrying.
The hashes above verify the two dataset files and model weights; tokenizer
and small configuration files are fetched at the pinned model revision.

Prepare the US-locale data with the repository script:

```powershell
$python = (Resolve-Path .venv\Scripts\python.exe).Path
& $python -u infra\prepare_esci.py --source artifacts\inputs\esci --output artifacts\esci\v1
if ($LASTEXITCODE -ne 0) { throw "Dataset preparation failed" }
```

For these pinned inputs, `dataset_info.json` records 1,818,825 examples and
1,215,854 products. No `bootstrap_assets.py` or AML submission is needed.

## 3. Evaluate both cleaning variants

This runs the existing trainer in evaluation-only mode. The experiment YAML
is recorded as provenance; **it does not automatically apply YAML settings
when the trainer is called directly**. The effective evaluation settings
are therefore passed explicitly:

```powershell
$python = (Resolve-Path .venv\Scripts\python.exe).Path
$env:PYTHONIOENCODING = "utf-8"
$env:HF_HUB_OFFLINE = "1"
$env:HF_HUB_DISABLE_TELEMETRY = "1"
$env:TQDM_DISABLE = "1"
$outputRoot = "artifacts\local_rtx4090"
New-Item -ItemType Directory -Path $outputRoot -Force | Out-Null
$common = @(
    "src\train_esci.py",
    "--data-dir", "artifacts\esci\v1",
    "--model-dir", "artifacts\models\qwen3-reranker-0.6b",
    "--prompt-file", "config\prompts\esci_v1.txt",
    "--experiment-config-file", "config\experiments\esci_v6_q20k_p6.yaml",
    "--eval-only", "--eval-queries", "1000",
    "--selection-queries", "250", "--selection-every-steps", "625",
    "--max-length", "512", "--eval-batch-size", "8",
    "--ndcg-k", "10", "--num-workers", "0", "--seed", "42",
    "--small-version"
)
$runs = @(
    @{ Folder = "baseline"; Cleaning = "basic_v1"; Display = "local-rtx4090-base-clean1-dev250-h750" },
    @{ Folder = "baseline_no_cleaning"; Cleaning = "none"; Display = "local-rtx4090-base-clean0-dev250-h750" }
)
foreach ($run in $runs) {
    $destination = Join-Path $outputRoot $run.Folder
    & $python -u @common --text-cleaning $run.Cleaning --metrics-output $destination --run-display-name $run.Display 2>&1 |
        Tee-Object -FilePath (Join-Path $outputRoot "$($run.Folder)_replay.log")
    if ($LASTEXITCODE -ne 0) { throw "Evaluation failed: $($run.Cleaning)" }
}
```

Each output folder contains `metrics.json`, `evaluation_split.json`,
`per_query_metrics.jsonl`, and `predictions.parquet`. Replaying into the same
folders overwrites those evaluation files; use a different `$outputRoot` to
preserve an earlier run.

Both runs should select the same 750 final query IDs and 15,268 candidates.
MLflow is optional; the warning about MLflow being unavailable does not
prevent local file outputs. The commands reproduce evaluation artifacts,
not the extra `execution_profile.json` collected by the measurement wrapper.
That wrapper's timing and memory methodology is described in the report.

## 4. Recompute the paired cleaning intervals

Run this from the same repository root after both evaluations. It checks
the local split, candidate/label order, and candidate counts before
resampling. It writes a new analysis file rather than modifying the
checked-in reference results:

```powershell
@'
import json
from pathlib import Path
import numpy as np
import pandas as pd

root = Path("artifacts") / "local_rtx4090"
clean = root / "baseline"
raw = root / "baseline_no_cleaning"
split = json.loads((clean / "evaluation_split.json").read_text())
assert split == json.loads((raw / "evaluation_split.json").read_text())
assert len(split["final_evaluation_query_ids"]) == 750
assert not set(split["development_query_ids"]) & set(split["final_evaluation_query_ids"])
cp = pd.read_parquet(clean / "predictions.parquet")
rp = pd.read_parquet(raw / "predictions.parquet")
assert cp[["query_id", "product_id", "gold_label"]].equals(rp[["query_id", "product_id", "gold_label"]])
cq = pd.read_json(clean / "per_query_metrics.jsonl", lines=True).set_index("query_id").sort_index()
rq = pd.read_json(raw / "per_query_metrics.jsonl", lines=True).set_index("query_id").sort_index()
assert cq.index.equals(rq.index)
assert (cq.candidate_count == rq.candidate_count).all()
keys = ["ndcg@10", "direct_precision@10", "direct_recall@10", "broad_precision@10", "broad_recall@10"]
delta = (cq[keys] - rq[keys]).to_numpy()
assert len(delta) == 750 and np.isfinite(delta).all()
rng = np.random.default_rng(42)
means = []
for _ in range(20):
    indices = rng.integers(0, len(delta), size=(1000, len(delta)))
    means.append(delta[indices].mean(axis=1))
intervals = np.percentile(np.concatenate(means), [2.5, 97.5], axis=0)
result = {
    key: {
        "basic_v1_minus_none": float(delta[:, i].mean()),
        "paired_95_interval": intervals[:, i].tolist(),
    }
    for i, key in enumerate(keys)
}
(root / "cleaning_ablation_replay.json").write_text(json.dumps(result, indent=2) + "\n")
print(json.dumps(result, indent=2))
'@ | .\.venv\Scripts\python.exe -
if ($LASTEXITCODE -ne 0) { throw "Paired cleaning analysis failed" }
```

For the recorded runs, every metric's interval includes zero. A replay can
vary with GPU kernels and software; do not treat these query-bootstrap
intervals as measurements of repeated-run variability.

## 5. Replay the sequential API check

In one terminal, start a single model-owning process on an unused loopback
port. Do not stop or replace another process if the port is occupied:

```powershell
.\.venv\Scripts\python.exe -u src\serve_esci.py --model-dir artifacts\models\qwen3-reranker-0.6b --data-dir artifacts\esci\v1 --prompt-file config\prompts\esci_v1.txt --query-count 20 --seed 42 --top-k 10 --batch-size 8 --max-length 512 --text-cleaning basic_v1 --device cuda --host 127.0.0.1 --port 8013 --diagnostics-jsonl artifacts\local_rtx4090\serving_diagnostics.jsonl
```

In a second terminal at the repository root, wait for the startup-ready log,
then verify readiness, perform one explicit warm-up, and run the existing
simulator:

```powershell
$baseUrl = "http://127.0.0.1:8013"
$bank = Invoke-RestMethod "$baseUrl/queries"
if ($bank.query_count -ne 20) { throw "Unexpected serving query bank" }
$payload = @{ query = $bank.queries[0].query } | ConvertTo-Json
$warmup = Invoke-RestMethod "$baseUrl/rank" -Method Post -ContentType "application/json" -Body $payload
if ($warmup.mode -ne "reranked") { throw "GPU reranker warm-up failed" }
.\.venv\Scripts\python.exe -u src\serve_esci_load_simulator.py --base-url $baseUrl --timeout-seconds 120 --output-jsonl artifacts\local_rtx4090\serving_load.jsonl
if ($LASTEXITCODE -ne 0) { throw "Serving benchmark failed" }
Invoke-WebRequest "$baseUrl/metrics" -OutFile artifacts\local_rtx4090\serving_metrics.prom
```

The simulator overwrites its output JSONL. Diagnostics append to their file;
use the recorded `run_id` to distinguish server launches. Stop the server
with Ctrl+C in its terminal after measurement. The measured reference did
not leave a server running.

For offline validation, run:

```powershell
.\.venv\Scripts\python.exe -B -m unittest discover -s tests -v
if ($LASTEXITCODE -ne 0) { throw "Repository unit tests failed" }
```

Do not upload local datasets, weights, raw predictions, query text, logs,
or virtual environments with the documentation/results contribution.
