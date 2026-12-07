#!/usr/bin/env python3
"""Summarize and compare ESCI serving diagnostics with the standard library."""

from __future__ import annotations

import argparse
import json
import math
from collections import Counter
from datetime import datetime
from pathlib import Path
from statistics import mean, median


def read_run(path: Path, run_id: str | None) -> tuple[dict, list[dict]]:
    events = []
    with path.open(encoding="utf-8") as stream:
        for number, line in enumerate(stream, 1):
            if not line.endswith("\n"):
                break  # A live writer may still be appending this record.
            try:
                events.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{number}: {exc.msg}") from exc
    startups = [
        event for event in events if event["event"] == "startup"
        and (run_id is None or event["run_id"] == run_id)
    ]
    if not startups:
        raise ValueError(f"{path}: no startup record for {run_id or 'any run'}")
    startup = startups[-1]
    return startup, [event for event in events if event["run_id"] == startup["run_id"]]


def distribution(values: list[float]) -> dict | None:
    if not values:
        return None
    values = sorted(values)
    return {
        "mean": mean(values),
        "p50": median(values),
        "p95": values[math.ceil(0.95 * len(values)) - 1],
    }


def summarize(rows: list[dict]) -> dict:
    summary = {
        "reranks": len(rows),
        "unique_queries": len({row["query_key"] for row in rows}),
    }
    if not rows:
        return summary
    batches = Counter(len(row["batch_shapes"]) for row in rows)
    tokens = sum(row["input_tokens"] for row in rows)
    slots = sum(row["padded_token_slots"] for row in rows)
    quality = [row["quality"] for row in rows if row.get("quality")]
    scores = {}
    for row in quality:
        for key, value in row.items():
            if "@" in key and value is not None:
                scores.setdefault(key, []).append(value)
    recall = {}
    for name in ("direct", "broad"):
        eligible = [
            (entry, row["quality"]["k"]) for row in rows
            if (entry := row.get("recall", {}).get(name, {})).get("recall_ceiling") is not None
        ]
        if eligible:
            recall[name] = {
                "eligible_observations": len(eligible),
                "mean_recall_ceiling": mean(entry["recall_ceiling"] for entry, _ in eligible),
                "mean_fraction_of_max_hits": mean(
                    entry["top_k_hits"] / min(k, entry["relevant_candidates"])
                    for entry, k in eligible
                ),
            }
    return {
        **summary,
        "candidates_per_request": distribution([row["candidate_count"] for row in rows]),
        "input_tokens_per_request": distribution([row["input_tokens"] for row in rows]),
        "batches_per_request": dict(sorted(batches.items())),
        "multi_batch_fraction": sum(count for size, count in batches.items() if size > 1) / len(rows),
        "overall_padding_fraction": (slots - tokens) / slots if slots else None,
        "queries_with_merged_variants": len({
            row["query_key"] for row in rows if row["raw_query_variant_count"] > 1
        }),
        "queries_with_duplicate_product_ids": len({
            row["query_key"] for row in rows if row["unique_product_count"] < row["candidate_count"]
        }),
        "prompts_at_token_limit": sum(row["prompts_at_token_limit"] for row in rows),
        "timing_ms": {
            name: distribution([row["timing"][name] for row in rows])
            for name in ("queue_ms", "preprocessing_ms", "inference_ms", "total_ms")
        },
        "quality": {key: {"mean": mean(values), "observations": len(values)} for key, values in scores.items()},
        "recall": recall,
    }


def arm_report(startup: dict, events: list[dict], rows: list[dict]) -> dict:
    timestamps = [datetime.fromisoformat(row["timestamp"]) for row in rows]
    elapsed = (max(timestamps) - min(timestamps)).total_seconds() if timestamps else 0
    return {
        "startup": startup,
        "logged_http_errors": dict(Counter(
            event["status_code"] for event in events if event["event"] == "rank_error"
        )),
        "completion_span_seconds": elapsed,
        "approx_rps_between_completions": (len(rows) - 1) / elapsed if elapsed else None,
        "summary": summarize(rows),
        "candidate_count_slices": {
            label: summarize([row for row in rows if low <= row["candidate_count"] <= high])
            for label, low, high in (("1-16", 1, 16), ("17-32", 17, 32),
                                     ("33-64", 33, 64), ("65+", 65, math.inf))
        },
    }


def compare(left: list[dict], right: list[dict]) -> dict:
    # Use the first completed request for each key in each arm.
    a = {row["query_key"]: row for row in reversed(left)}
    b = {row["query_key"]: row for row in reversed(right)}
    groups: dict[str, list[tuple[dict, dict]]] = {
        name: [] for name in ("same_inputs", "pool_changed", "order_changed", "prompts_changed")
    }
    for key in sorted(a.keys() & b.keys()):
        old, new = a[key], b[key]
        group = "same_inputs"
        for field, mismatch in (
            ("candidate_pool_sha256", "pool_changed"),
            ("candidate_order_sha256", "order_changed"),
            ("encoded_prompts_sha256", "prompts_changed"),
        ):
            if old[field] != new[field]:
                group = mismatch
                break
        groups[group].append((old, new))
    return {
        "paired_queries": {
            name: {
                "count": len(pairs),
                "left": summarize([old for old, _ in pairs]),
                "right": summarize([new for _, new in pairs]),
                "right_minus_left_total_ms": distribution([
                    new["timing"]["total_ms"] - old["timing"]["total_ms"]
                    for old, new in pairs
                ]),
            }
            for name, pairs in groups.items()
        },
        "observed_only_on_left": summarize([row for key, row in a.items() if key not in b]),
        "observed_only_on_right": summarize([row for key, row in b.items() if key not in a]),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("left", type=Path)
    parser.add_argument("right", type=Path, nargs="?")
    parser.add_argument("--left-run-id", help="Defaults to the latest startup in the left log.")
    parser.add_argument("--right-run-id", help="Defaults to the latest startup in the right log.")
    args = parser.parse_args()
    report = {}
    reranks = {}
    try:
        for name in ("left", "right"):
            path = getattr(args, name)
            if path is not None:
                startup, events = read_run(path, getattr(args, f"{name}_run_id"))
                rows = [event for event in events if event["event"] == "rerank"]
                reranks[name] = rows
                report[name] = arm_report(startup, events, rows)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    if args.right is not None:
        report["comparison"] = compare(reranks["left"], reranks["right"])
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
