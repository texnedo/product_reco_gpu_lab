#!/usr/bin/env python3
"""Sequentially replay a random sample of queries from the ESCI serving API."""

from __future__ import annotations

import argparse
import json
import logging
import math
import statistics
import sys
import time
from contextlib import nullcontext
from pathlib import Path
from typing import Iterable, TextIO

from serving_workload import (
    ServerUnavailable, query_texts, read_query_file, request_json, seeded_query_order,
)


LOGGER = logging.getLogger("esci-load-simulator")


def percentile(values: Iterable[float], fraction: float) -> float:
    ordered = sorted(values)
    if not ordered:
        return 0.0
    index = max(0, math.ceil(fraction * len(ordered)) - 1)
    return ordered[index]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    parser.add_argument("--timeout-seconds", type=float, default=120.0)
    parser.add_argument(
        "--reconnect-interval-seconds", type=float, default=5.0,
        help="Delay between readiness probes while the server is unavailable.",
    )
    parser.add_argument("--seed", type=int, default=42, help="Query replay seed.")
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument(
        "--query-limit",
        type=int,
        help="Replay this many distinct queries. Defaults to the entire bank.",
    )
    selection.add_argument(
        "--queries-file", type=Path,
        help="Replay a JSON array in file order and fail on the first request error.",
    )
    parser.add_argument(
        "--output-jsonl",
        type=Path,
        help="Optionally write each complete /rank response and client timing.",
    )
    parser.add_argument("--log-level", default="INFO")
    return parser.parse_args()


def run(args: argparse.Namespace) -> int:
    if args.timeout_seconds <= 0:
        raise ValueError("timeout-seconds must be positive")
    if args.query_limit is not None and args.query_limit <= 0:
        raise ValueError("query-limit must be positive")
    if not math.isfinite(args.reconnect_interval_seconds) or args.reconnect_interval_seconds <= 0:
        raise ValueError("reconnect-interval-seconds must be finite and positive")
    base_url = args.base_url.rstrip("/")
    fixed_queries = read_query_file(args.queries_file) if args.queries_file is not None else None
    if args.output_jsonl is not None:
        args.output_jsonl.parent.mkdir(parents=True, exist_ok=True)
    output = args.output_jsonl.open("w", encoding="utf-8") if args.output_jsonl else nullcontext()
    with output as output_handle:
        if fixed_queries is not None:
            interrupted, failures = replay_queries(
                args, base_url, fixed_queries, 1, output_handle, stop_on_error=True,
            )
            return int(interrupted or bool(failures))
        replay = 1
        had_failures = False
        while True:
            queries = fetch_queries(args, base_url, recovering=replay > 1)
            if not queries:
                return int(had_failures)
            interrupted, failures = replay_queries(args, base_url, queries, replay, output_handle)
            had_failures |= bool(failures)
            if not interrupted:
                return int(had_failures)
            replay += 1


def fetch_queries(args: argparse.Namespace, base_url: str, *, recovering: bool) -> list[str]:
    fetch_started = time.perf_counter()
    waiting = recovering
    while True:
        if waiting:
            time.sleep(args.reconnect_interval_seconds)
        try:
            available = request_json("GET", f"{base_url}/queries", args.timeout_seconds)
            break
        except ServerUnavailable as exc:
            if not waiting:
                LOGGER.warning("Waiting for the server: %s", exc)
            waiting = True
    fetch_ms = (time.perf_counter() - fetch_started) * 1_000
    queries = query_texts(available)
    LOGGER.info(
        "Loaded %d queries from %s/queries in %.3f ms",
        len(queries),
        base_url,
        fetch_ms,
    )
    if not queries:
        LOGGER.warning("The service returned no queries; nothing to simulate")
        return []
    if args.query_limit is not None and args.query_limit > len(queries):
        if not recovering:
            raise ValueError(
                f"query-limit {args.query_limit} exceeds the {len(queries)} available queries"
            )
        LOGGER.warning("Refreshed bank has only %d queries; replaying all of them", len(queries))
    queries = seeded_query_order(queries, args.seed)[: args.query_limit]
    LOGGER.info("Replaying %d queries without replacement with seed=%d", len(queries), args.seed)

    return queries


def replay_queries(
    args: argparse.Namespace, base_url: str, queries: list[str],
    replay: int, output_handle: TextIO | None,
    *, stop_on_error: bool = False,
) -> tuple[bool, int]:
    client_latencies: list[float] = []
    server_latencies: list[float] = []
    inference_latencies: list[float] = []
    total_candidates = 0
    failures = 0
    interrupted = False
    simulation_started = time.perf_counter()
    for index, query in enumerate(queries, start=1):
        request_started = time.perf_counter()
        try:
            response = request_json(
                "POST",
                f"{base_url}/rank",
                args.timeout_seconds,
                {"query": query},
            )
            client_ms = (time.perf_counter() - request_started) * 1_000
            timing = response.get("timing", {})
            server_ms = float(timing.get("total_ms", 0.0))
            inference_ms = float(timing.get("inference_ms", 0.0))
            candidate_count = int(response.get("candidate_count", 0))
            results = response.get("results", [])
            first = results[0] if isinstance(results, list) and results else {}

            client_latencies.append(client_ms)
            server_latencies.append(server_ms)
            inference_latencies.append(inference_ms)
            total_candidates += candidate_count
            LOGGER.info(
                "request=%d/%d mode=%s candidate_seed=%s candidates=%d "
                "client_ms=%.3f server_ms=%.3f inference_ms=%.3f "
                "top_product=%s top_label=%s top_score=%s query=%r",
                index,
                len(queries),
                response.get("mode"),
                response.get("candidate_seed"),
                candidate_count,
                client_ms,
                server_ms,
                inference_ms,
                first.get("product_id"),
                first.get("esci_label"),
                first.get("score"),
                query,
            )
            record = {
                "request_index": index,
                "start_offset_ms": (request_started - simulation_started) * 1_000,
                "client_ms": round(client_ms, 3),
                "response": response,
            }
        except ServerUnavailable as exc:
            if stop_on_error:
                LOGGER.error("Fixed replay interrupted: %s", exc)
            else:
                LOGGER.warning("Pausing ranking and waiting for a refreshed query bank: %s", exc)
            interrupted = True
            record = {"request_index": index, "query": query, "error": str(exc)}
        except RuntimeError as exc:
            failures += 1
            LOGGER.error(
                "request=%d/%d query=%r failed: %s",
                index,
                len(queries),
                query,
                exc,
            )
            record = {
                "request_index": index,
                "query": query,
                "error": str(exc),
            }
        if output_handle is not None:
            record["schema_version"] = 1
            record["replay"] = replay
            output_handle.write(json.dumps(record, ensure_ascii=False) + "\n")
            output_handle.flush()
        if interrupted or (stop_on_error and failures):
            break

    elapsed_seconds = time.perf_counter() - simulation_started
    successes = len(client_latencies)
    if successes:
        warm_latencies = client_latencies[1:] or client_latencies
        LOGGER.info(
            "summary queries=%d successes=%d failures=%d candidates=%d "
            "elapsed_s=%.3f query_rps=%.3f candidate_rps=%.3f "
            "client_ms[min/mean/p50/p95/max]=%.3f/%.3f/%.3f/%.3f/%.3f "
            "warm_client_mean_ms=%.3f server_mean_ms=%.3f "
            "inference_mean_ms=%.3f",
            len(queries),
            successes,
            failures,
            total_candidates,
            elapsed_seconds,
            successes / elapsed_seconds,
            total_candidates / elapsed_seconds,
            min(client_latencies),
            statistics.fmean(client_latencies),
            percentile(client_latencies, 0.50),
            percentile(client_latencies, 0.95),
            max(client_latencies),
            statistics.fmean(warm_latencies),
            statistics.fmean(server_latencies),
            statistics.fmean(inference_latencies),
        )
    elif not interrupted:
        LOGGER.error("All %d ranking requests failed", len(queries))
    return interrupted, failures


def main() -> int:
    args = parse_args()
    logging.basicConfig(
        level=getattr(logging, args.log_level.upper(), logging.INFO),
        format="%(asctime)s %(levelname)s %(name)s %(message)s",
    )
    try:
        return run(args)
    except (OSError, RuntimeError, ValueError) as exc:
        LOGGER.error("%s", exc)
        return 2


if __name__ == "__main__":
    sys.exit(main())
