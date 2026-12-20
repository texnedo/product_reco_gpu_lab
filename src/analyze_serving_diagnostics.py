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


def summarize_profile_details(profiles: list[dict]) -> dict:
    details = [profile["detail"] for profile in profiles if profile.get("detail")]
    summary = {
        "samples": len(details),
        "trace_files": [detail["trace_file"] for detail in details],
    }
    for field in ("gpu_span_ms", "gpu_active_ms", "gpu_idle_ms"):
        summary[field] = distribution([detail[field] for detail in details if detail[field] is not None])
    for field, time_fields in (
        ("operators", ("cpu_ms", "cuda_ms")),
        ("gpu_operations", ("duration_ms",)),
        ("cuda_api_calls", ("duration_ms",)),
    ):
        totals: dict[str, dict] = {}
        for detail in details:
            for row in detail[field]:
                entry = totals.setdefault(row["name"], {"name": row["name"], "calls": 0, **dict.fromkeys(time_fields, 0.0)})
                entry["calls"] += row["calls"]
                for key in time_fields:
                    entry[key] += row[key]
        summary[field] = sorted(totals.values(), key=lambda row: row[time_fields[0]], reverse=True)
    return summary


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
    cached = [row["prefix_cache"] for row in rows if row.get("prefix_cache")]
    reused_tokens = sum(record["reused_tokens"] for record in cached)
    global_reused_tokens = sum(record.get("global_reused_tokens", 0) for record in cached)
    stage_times: dict[str, list[float]] = {}
    profiles = [record["prefill_profile"] for record in cached if record.get("prefill_profile")]
    operator_times: dict[str, dict[str, list[float]]] = {}
    for profile in profiles:
        for activity, operations in profile["operator_ms"].items():
            for operation, elapsed in operations.items():
                operator_times.setdefault(activity, {}).setdefault(operation, []).append(elapsed)
    for record in cached:
        for stage, elapsed in record["stage_ms"].items():
            stage_times.setdefault(stage, []).append(elapsed)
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
        "prefix_cache": {
            "requests_using_cache": len(cached),
            "reused_tokens": reused_tokens,
            "reused_input_fraction": reused_tokens / tokens if tokens else None,
            "global_reused_tokens": global_reused_tokens,
            "global_reused_input_fraction": global_reused_tokens / tokens if tokens else None,
            "processed_input_tokens": tokens - reused_tokens,
            "processed_token_slots": slots - reused_tokens,
            "stage_ms": {stage: distribution(values) for stage, values in stage_times.items()},
            "prefill_profile": {
                "samples": len(profiles),
                "concat_calls": distribution([profile["concat_calls"] for profile in profiles]),
                "operator_ms": {
                    activity: {operation: distribution(values) for operation, values in operations.items()}
                    for activity, operations in operator_times.items()
                },
                "detail": summarize_profile_details(profiles),
            },
        },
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
                "right_minus_left_inference_ms": distribution([
                    new["timing"]["inference_ms"] - old["timing"]["inference_ms"]
                    for old, new in pairs
                ]),
            }
            for name, pairs in groups.items()
        },
        "observed_only_on_left": summarize([row for key, row in a.items() if key not in b]),
        "observed_only_on_right": summarize([row for key, row in b.items() if key not in a]),
    }


def read_client_results(path: Path, queries: list[str]) -> list[dict]:
    with path.open(encoding="utf-8") as stream:
        records = [json.loads(line) for line in stream]
    if len(records) != len(queries):
        raise ValueError(f"{path}: expected {len(queries)} result records, got {len(records)}")
    for index, (query, row) in enumerate(zip(queries, records), start=1):
        if not isinstance(row, dict):
            raise ValueError(f"{path}:{index}: expected a result object")
        response = row.get("response")
        if (
            row.get("schema_version") != 1 or row.get("request_index") != index
            or row.get("replay", 1) != 1 or "error" in row or not isinstance(response, dict)
            or not nonnegative_number(row.get("client_ms"))
        ):
            raise ValueError(f"{path}:{index}: invalid or failed client result")
        candidates = response.get("candidate_count")
        results = response.get("results")
        if (
            response.get("mode") != "reranked" or response.get("query") != query
            or type(candidates) is not int or candidates <= 0
            or not isinstance(results, list) or not 0 < len(results) <= candidates
            or any(
                not isinstance(result, dict) or not isinstance(result.get("product_id"), str)
                or type(result.get("score")) not in (int, float) or not math.isfinite(result["score"])
                for result in results
            )
        ):
            raise ValueError(f"{path}:{index}: invalid rerank response for {query!r}")
    return records


def nonnegative_number(value: object) -> bool:
    return type(value) in (int, float) and math.isfinite(value) and value >= 0


def client_report(records: list[dict], process_seconds: float) -> dict:
    offsets = [row.get("start_offset_ms") for row in records]
    duration = process_seconds
    time_source = "client_process"
    if any(offset is not None for offset in offsets):
        if not all(nonnegative_number(offset) for offset in offsets) or offsets != sorted(offsets):
            raise ValueError("Client start_offset_ms values must be nonnegative and ordered")
        last_completion = max(offset + row["client_ms"] for offset, row in zip(offsets, records))
        replay_seconds = (last_completion - offsets[0]) / 1_000
        if replay_seconds > 0:
            duration = replay_seconds
            time_source = "request_offsets"
    candidates = sum(row["response"]["candidate_count"] for row in records)
    quality = {}
    for row in records:
        for key, score in (row["response"].get("quality") or {}).items():
            if "@" in key and nonnegative_number(score):
                quality.setdefault(key, []).append(score)
    return {
        "completed_queries": len(records),
        "candidate_pairs": candidates,
        "client_process_seconds": process_seconds,
        "throughput_interval_seconds": duration,
        "throughput_time_source": time_source,
        "requests_per_second": len(records) / duration,
        "candidate_pairs_per_second": candidates / duration,
        "client_latency_ms": distribution([row["client_ms"] for row in records]),
        "quality": {key: {"mean": mean(values), "observations": len(values)} for key, values in quality.items()},
    }


def compare_clients(left: list[dict], right: list[dict], left_summary: dict, right_summary: dict) -> dict:
    baseline = {row["response"]["query"]: row for row in left}
    pairs = [
        (baseline[row["response"]["query"]], row)
        for row in right if row["response"]["query"] in baseline
    ]
    matching_rankings = sum(
        [item["product_id"] for item in before["response"]["results"]]
        == [item["product_id"] for item in after["response"]["results"]]
        for before, after in pairs
    )
    quality_before = left_summary["quality"]
    quality_after = right_summary["quality"]
    return {
        "matched_queries": len(pairs),
        "matching_rankings": matching_rankings,
        "right_minus_left_client_ms": distribution([
            after["client_ms"] - before["client_ms"] for before, after in pairs
        ]),
        "right_minus_left_client_p95_ms": (
            right_summary["client_latency_ms"]["p95"] - left_summary["client_latency_ms"]["p95"]
        ),
        "right_minus_left_requests_per_second": (
            right_summary["requests_per_second"] - left_summary["requests_per_second"]
        ),
        "right_minus_left_candidate_pairs_per_second": (
            right_summary["candidate_pairs_per_second"] - left_summary["candidate_pairs_per_second"]
        ),
        "right_minus_left_mean_quality": {
            key: quality_after[key]["mean"] - quality_before[key]["mean"]
            for key in sorted(quality_before.keys() & quality_after.keys())
        },
        "same_throughput_time_source": (
            left_summary["throughput_time_source"] == right_summary["throughput_time_source"]
        ),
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
