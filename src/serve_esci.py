#!/usr/bin/env python3
"""Serve a minimal ESCI candidate simulation and Qwen reranking endpoint.

The service deliberately does not implement retrieval yet. At startup it
samples complete query groups from ESCI and keeps those product candidates in
memory in a shuffled, deterministic order. A request supplies only one of the
sampled query strings; the service scores its candidates with the trained
Qwen reranker and returns the top results.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import random
import threading
import time
from collections import defaultdict
from collections.abc import Iterator
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass
from itertools import count
from pathlib import Path
from typing import Any
from uuid import uuid4

import duckdb
import torch
from fastapi import FastAPI, HTTPException, Request, Response
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest
from pydantic import BaseModel, ConfigDict, Field
from transformers import AutoModelForCausalLM, AutoTokenizer
import uvicorn

from device_timing import DeviceStageTimings
from esci_core import (
    BROAD_RELEVANT,
    DIRECT_RELEVANT,
    GRADE,
    TEXT_CLEANING_MODES,
    product_document,
    ranking_metrics,
    safe_text,
)
from prefix_cache import PREFIX_CACHE_MODES, create_prefix_cache
from reranker_runtime import (
    PromptEncoding,
    encode_reranker_input,
    forward_yes_no,
    native_answer_token_ids,
)
from serving_diagnostics import ServingDiagnostics, fingerprint
from serving_metrics import ServingMetrics


LOGGER = logging.getLogger("esci-serving")
PROJECT_ROOT = Path(__file__).resolve().parents[1]
EXAMPLES_FILE = "shopping_queries_dataset_examples.parquet"
PRODUCTS_FILE = "shopping_queries_dataset_products.parquet"


@dataclass(frozen=True)
class CandidateGroup:
    query: str
    products: tuple[dict[str, Any], ...]


class RankRequest(BaseModel):
    """The only online input; candidates come from the in-memory simulation."""

    model_config = ConfigDict(extra="forbid")

    query: str = Field(min_length=1, max_length=2_000)


def normalize_query(value: str) -> str:
    """Make lookup forgiving without changing the text sent to Qwen."""
    return " ".join(value.split()).casefold()


def load_candidate_groups(
    data_dir: Path,
    query_count: int,
    split: str,
    small_version: bool,
    seed: int,
    shuffle_candidates: bool = True,
) -> dict[str, CandidateGroup]:
    """Load complete US-locale product groups for a random query sample."""
    if query_count <= 0:
        raise ValueError("query-count must be positive")
    examples = data_dir / EXAMPLES_FILE
    products = data_dir / PRODUCTS_FILE
    missing = [str(path) for path in (examples, products) if not path.is_file()]
    if missing:
        raise FileNotFoundError("Missing ESCI data file(s): " + ", ".join(missing))

    # We sample query text rather than rows, then join every associated example.
    # Consequently candidate recall is 100% for this simulation; no retrieval
    # quality claim should be inferred from the endpoint's ranking metrics.
    small_filter = "AND e.small_version = 1" if small_version else ""
    query = f"""
        WITH eligible AS (
            SELECT *
            FROM read_parquet(?) e
            WHERE e.split = ? AND e.product_locale = 'us' {small_filter}
        ),
        selected_queries AS (
            SELECT query
            FROM eligible
            GROUP BY query
            ORDER BY hash(query || ':{int(seed)}')
            LIMIT {int(query_count)}
        )
        SELECT
            e.example_id,
            e.query_id,
            e.query,
            e.product_id,
            e.esci_label,
            p.product_title,
            p.product_description,
            p.product_bullet_point,
            p.product_brand,
            p.product_color
        FROM eligible e
        JOIN selected_queries q USING (query)
        LEFT JOIN read_parquet(?) p
          ON e.product_id = p.product_id
         AND e.product_locale = p.product_locale
        ORDER BY e.query, e.query_id, e.example_id
    """
    connection = duckdb.connect()
    try:
        cursor = connection.execute(
            query, [str(examples), split, str(products)]
        )
        column_names = [description[0] for description in cursor.description]
        rows = [dict(zip(column_names, values)) for values in cursor.fetchall()]
    finally:
        connection.close()
    if not rows:
        raise RuntimeError(
            f"No candidate groups found for split={split!r}, product_locale='us'"
        )

    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    original_queries: dict[str, str] = {}
    for row in rows:
        query_text = safe_text(row["query"])
        key = normalize_query(query_text)
        original_queries.setdefault(key, query_text)
        grouped[key].append(row)

    result = {}
    for key, candidates in grouped.items():
        if shuffle_candidates:
            # Fixed-seed mode shuffles once at startup, making every request
            # reproducible while hiding the dataset's original row ordering.
            random.Random(f"{seed}:{key}").shuffle(candidates)
        result[key] = CandidateGroup(
            query=original_queries[key], products=tuple(candidates)
        )
    LOGGER.info(
        "Loaded %d products across %d simulated query groups from split=%s",
        len(rows),
        len(result),
        split,
    )
    return result


def shared_prefix_length(encoded: list[list[int]]) -> int:
    """Count the identical leading token IDs across two or more prompts."""
    if len(encoded) < 2:
        return 0
    first, last = min(encoded), max(encoded)
    for index, (left, right) in enumerate(zip(first, last)):
        if left != right:
            return index
    return min(len(first), len(last))


def right_pad(
    encoded: list[list[int]], pad_token_id: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Create the same right-padded tensors used by training and evaluation."""
    max_length = max(len(token_ids) for token_ids in encoded)
    input_ids = torch.full(
        (len(encoded), max_length), pad_token_id, dtype=torch.long
    )
    attention_mask = torch.zeros_like(input_ids)
    for row_index, token_ids in enumerate(encoded):
        length = len(token_ids)
        input_ids[row_index, :length] = torch.tensor(token_ids, dtype=torch.long)
        attention_mask[row_index, :length] = 1
    return input_ids, attention_mask


def padded_slots_for_lengths(lengths: list[int], batch_size: int) -> int:
    slots = 0
    for start in range(0, len(lengths), batch_size):
        batch = lengths[start : start + batch_size]
        slots += len(batch) * max(batch)
    return slots


def length_batch_positions(encoded: list[list[int]], batch_size: int) -> list[int] | None:
    """Group nearby lengths when the new grouping reduces padded slots."""
    if not 1 < batch_size < len(encoded):
        return None
    lengths = [len(prompt) for prompt in encoded]
    positions = sorted(range(len(lengths)), key=lengths.__getitem__)
    sorted_lengths = [lengths[index] for index in positions]
    if padded_slots_for_lengths(sorted_lengths, batch_size) < padded_slots_for_lengths(lengths, batch_size):
        return positions
    return None


class EsciRankService:
    """Serve candidates, optionally owning one serialized GPU model."""

    def __init__(
        self,
        model: Any | None,
        tokenizer: Any | None,
        device: torch.device | None,
        prompt_encoding: PromptEncoding | None,
        candidate_groups: dict[str, CandidateGroup],
        text_cleaning: str,
        batch_size: int,
        top_k: int,
        model_name: str | None,
        seed: int,
        random_seed: bool,
        batch_order: str = "candidate",
        prefix_cache: str = "off",
        prefix_profile_every: int = 0,
        prefix_profile_trace_dir: Path | None = None,
    ) -> None:
        if batch_size <= 0 or top_k <= 0:
            raise ValueError("batch-size and top-k must be positive")
        if batch_order not in ("candidate", "length"):
            raise ValueError("batch-order must be candidate or length")
        if prefix_profile_every < 0 or (prefix_profile_every and prefix_cache == "off"):
            raise ValueError("--prefix-profile-every requires a nonnegative interval and an enabled cache")
        if prefix_profile_trace_dir is not None and not prefix_profile_every:
            raise ValueError("--prefix-profile-trace-dir requires a positive --prefix-profile-every")
        model_parts = (model, tokenizer, device, prompt_encoding)
        if any(part is not None for part in model_parts) and not all(
            part is not None for part in model_parts
        ):
            raise ValueError(
                "model, tokenizer, device, and prompt encoding must be "
                "configured together"
            )
        if tokenizer is not None and tokenizer.pad_token_id is None:
            raise RuntimeError("Tokenizer has no pad token ID")
        self.model = model
        self.tokenizer = tokenizer
        self.device = device
        self.prompt_encoding = prompt_encoding
        self.candidate_groups = candidate_groups
        self.text_cleaning = text_cleaning
        self.batch_size = batch_size
        self.batch_order = batch_order
        self.prefix_cache = prefix_cache
        self.prefix_profile_every = prefix_profile_every
        self.prefix_profile_trace_dir = prefix_profile_trace_dir
        if self.prefix_profile_trace_dir is not None:
            self.prefix_profile_trace_dir.mkdir(parents=True, exist_ok=True)
        self.prefix_profile_requests = count(1) if prefix_profile_every else None
        self.top_k = top_k
        self.model_name = model_name
        self.seed = seed
        self.random_seed = random_seed
        self.diagnostics: ServingDiagnostics | None = None
        self.random_source = random.SystemRandom()
        self.yes_no_token_tensor = None
        if tokenizer is not None:
            answer_ids = native_answer_token_ids(tokenizer)
            self.yes_no_token_tensor = torch.tensor(
                [answer_ids["yes"], answer_ids["no"]],
                dtype=torch.long,
                device=device,
            )
        # A single process should own a single GPU model. Requests wait here
        # instead of starting overlapping forwards with unpredictable memory.
        self.model_lock = threading.Lock()
        self.metrics = ServingMetrics()
        self.kv_prefix = create_prefix_cache(
            prefix_cache, model, device, prompt_encoding, batch_size=batch_size,
        )

    @contextmanager
    def model_slot(self) -> Iterator[float]:
        queue_started = time.perf_counter()
        if not self.model_lock.acquire(blocking=False):
            with self.metrics.queue_depth.track_inprogress():
                self.model_lock.acquire()
        try:
            queue_seconds = time.perf_counter() - queue_started
            self.metrics.queue_duration.observe(queue_seconds)
            with self.metrics.requests_running.track_inprogress():
                yield queue_seconds
        finally:
            self.model_lock.release()

    def available_query_examples(self, limit: int = 10) -> list[str]:
        return [
            group.query
            for group in list(self.candidate_groups.values())[:limit]
        ]

    def available_queries(self) -> list[dict[str, Any]]:
        """Describe the complete in-memory candidate sample."""
        return [
            {
                "query": group.query,
                "candidate_count": len(group.products),
            }
            for group in self.candidate_groups.values()
        ]

    def candidates_for_request(
        self, group: CandidateGroup
    ) -> tuple[CandidateGroup, int]:
        """Return a request-local candidate order and the seed that made it."""
        if not self.random_seed:
            return group, self.seed
        candidate_seed = self.random_source.getrandbits(32)
        candidates = list(group.products)
        random.Random(
            f"{candidate_seed}:{normalize_query(group.query)}"
        ).shuffle(candidates)
        return (
            CandidateGroup(query=group.query, products=tuple(candidates)),
            candidate_seed,
        )

    def unranked_candidates(
        self,
        group: CandidateGroup,
        candidate_seed: int,
        request_started: float,
    ) -> dict[str, Any]:
        """Return the shuffled retrieval simulation without model scoring."""
        preprocessing_started = time.perf_counter()
        results = [
            {
                "input_position": input_position,
                "product_id": str(product["product_id"]),
                "title": safe_text(product["product_title"]),
                "esci_label": product["esci_label"],
            }
            for input_position, product in enumerate(group.products)
        ]
        preprocessing_ms = (
            time.perf_counter() - preprocessing_started
        ) * 1_000
        total_ms = (time.perf_counter() - request_started) * 1_000
        timing = {
            "queue_ms": 0.0,
            "preprocessing_ms": round(preprocessing_ms, 3),
            "inference_ms": 0.0,
            "total_ms": round(total_ms, 3),
        }
        LOGGER.info(
            "candidates_only query=%r candidate_seed=%d candidates=%d "
            "total_ms=%.3f",
            group.query,
            candidate_seed,
            len(results),
            total_ms,
        )
        return {
            "mode": "candidates_only",
            "query": group.query,
            "candidate_seed": candidate_seed,
            "candidate_count": len(group.products),
            "returned_count": len(results),
            "model": None,
            "results": results,
            "timing": timing,
        }

    def rank(self, requested_query: str) -> dict[str, Any]:
        request_started = time.perf_counter()

        # Get candidate list based on the ESCI mapping of query to candidates, could be replaced later with selection stage / ANN lookup
        group = self.candidate_groups.get(normalize_query(requested_query))
        if group is None:
            raise KeyError(requested_query)
        group, candidate_seed = self.candidates_for_request(group)
        candidate_count = len(group.products)
        self.metrics.candidate_pairs.inc(candidate_count)
        self.metrics.candidates_per_request.observe(candidate_count)

        # Debug-only mode to return randomly ordered candidates
        if self.model is None:
            return self.unranked_candidates(
                group, candidate_seed, request_started
            )

        # Main ranking logic based on QWEN
        prefix_cache_diagnostics = None
        with self.model_slot() as queue_seconds:
            queue_ms = queue_seconds * 1_000
            preprocessing_started = time.perf_counter()
            encoded = [
                encode_reranker_input(
                    self.tokenizer,
                    self.prompt_encoding,
                    group.query,
                    product_document(product, self.text_cleaning),
                )
                for product in group.products
            ]
            preprocessing_ms = (
                time.perf_counter() - preprocessing_started
            ) * 1_000
            self.metrics.tokenization_duration.observe(preprocessing_ms / 1_000)
            shared_length = shared_prefix_length(encoded)
            if len(encoded) > 1:
                self.metrics.shared_prefix_tokens.labels(
                    scope="request"
                ).observe(shared_length)
            if self.device.type == "cuda":
                torch.cuda.synchronize(self.device)
            inference_started = time.perf_counter()
            batch_prompts = encoded
            batch_positions = None
            if self.batch_order == "length":
                batch_positions = length_batch_positions(encoded, self.batch_size)
            if batch_positions is not None:
                batch_prompts = [encoded[index] for index in batch_positions]
            scores: list[float] = []
            batch_count = 0
            batch_shapes: list[tuple[int, int]] = []
            with torch.inference_mode():
                prefix_state = None
                if self.kv_prefix is not None:
                    cache_timings = DeviceStageTimings(self.device)
                    profile_request = (
                        self.prefix_profile_requests is not None
                        and next(self.prefix_profile_requests) % self.prefix_profile_every == 0
                    )
                    trace_path = None
                    if profile_request and self.prefix_profile_trace_dir is not None:
                        trace_path = self.prefix_profile_trace_dir / f"prefill-{uuid4().hex}.json"
                    prefix_state = self.kv_prefix.prepare_request(
                        encoded, shared_length, cache_timings, profile_request=profile_request, trace_path=trace_path,
                    )
                prefix_length = prefix_state.length if prefix_state is not None else 0
                for start in range(0, len(batch_prompts), self.batch_size):
                    batch = batch_prompts[start : start + self.batch_size]
                    model_inputs = [prompt[prefix_length:] for prompt in batch] if prefix_length else batch
                    batch_ids, batch_mask = right_pad(
                        model_inputs,
                        self.tokenizer.pad_token_id,
                    )
                    batch_ids = batch_ids.to(self.device)
                    batch_mask = batch_mask.to(self.device)
                    # Keep existing workload and padding metrics in full-prompt units.
                    context_width = prefix_length + batch_ids.shape[1]
                    self.metrics.observe_batch_tokens(
                        [len(prompt) for prompt in batch], len(batch) * context_width
                    )
                    if len(batch) > 1:
                        self.metrics.shared_prefix_tokens.labels(
                            scope="batch"
                        ).observe(shared_prefix_length(batch))
                    self.metrics.batch_size.observe(len(batch))
                    if self.diagnostics is not None:
                        batch_shapes.append((len(batch), context_width))
                    batch_cache = None
                    if prefix_state is not None:
                        with cache_timings.measure("prepare"):
                            batch_cache = prefix_state.fork(len(batch))
                    with (
                        self.metrics.model_forward_duration.time(),
                        cache_timings.measure("continuation") if prefix_state is not None else nullcontext(),
                    ):
                        _, batch_scores = forward_yes_no(
                            self.model,
                            batch_ids,
                            batch_mask,
                            self.yes_no_token_tensor,
                            prefix_cache=batch_cache,
                        )
                        cpu_scores = batch_scores.float().cpu()
                    scores.extend(cpu_scores.tolist())
                    del batch_cache
                    batch_count += 1
            if self.device.type == "cuda":
                # CUDA launches are asynchronous. Synchronization makes the
                # reported inference time represent completed GPU work.
                torch.cuda.synchronize(self.device)
            inference_ms = (time.perf_counter() - inference_started) * 1_000
            if prefix_state is not None:
                global_tokens = prefix_state.global_tokens
                prefill_profile = prefix_state.prefill_profile
                del prefix_state
                reused_tokens = prefix_length * (len(encoded) - 1) + global_tokens
                stage_ms = cache_timings.totals_ms()
                self.metrics.prefix_cache_reused_tokens.inc(reused_tokens)
                self.metrics.global_prefix_cache_reused_tokens.inc(global_tokens)
                for stage, elapsed_ms in stage_ms.items():
                    self.metrics.prefix_cache_stage_duration.labels(stage=stage).observe(elapsed_ms / 1_000)
                prefix_cache_diagnostics = {
                    "prefix_tokens": prefix_length,
                    "reused_tokens": reused_tokens,
                    "global_reused_tokens": global_tokens,
                    "stage_ms": stage_ms,
                }
                if prefill_profile is not None:
                    prefix_cache_diagnostics["prefill_profile"] = prefill_profile
                    for activity, operations in prefill_profile["operator_ms"].items():
                        for operation, elapsed_ms in operations.items():
                            self.metrics.prefix_prefill_profile_duration.labels(
                                activity=activity, operation=operation,
                            ).observe(elapsed_ms / 1_000)

        if batch_positions is not None:
            # Restore the original product association and tie-break order.
            original_scores = [0.0] * len(encoded)
            for position, score in zip(batch_positions, scores, strict=True):
                original_scores[position] = score
            scores = original_scores

        ranked = sorted(
            enumerate(zip(group.products, scores)),
            key=lambda item: (-item[1][1], item[0]),
        )
        gold_labels = [product["esci_label"] for product in group.products]
        quality = None
        if gold_labels and all(label in GRADE for label in gold_labels):
            _, (quality_row,) = ranking_metrics(
                [0] * len(gold_labels), gold_labels, scores, self.top_k
            )
            quality = {"k": self.top_k}
            for name, value in quality_row.items():
                if name in ("query_id", "candidate_count"):
                    continue
                quality[name] = value
                if "@" in name and value is not None:
                    metric_name = name.split("@", 1)[0]
                    self.metrics.ranking_quality.labels(
                        metric=metric_name, k=self.top_k
                    ).observe(value)
        results = []
        for rank, (input_position, (product, score)) in enumerate(
            ranked[: self.top_k], start=1
        ):
            results.append(
                {
                    "rank": rank,
                    "product_id": str(product["product_id"]),
                    "title": safe_text(product["product_title"]),
                    "score": score,
                    "input_position": input_position,
                    # This is returned only because this endpoint is a dataset
                    # lab. It is not read by the model and would not exist in
                    # a production catalog response.
                    "esci_label": product["esci_label"],
                }
            )
        total_ms = (time.perf_counter() - request_started) * 1_000
        self.metrics.batches_per_request.observe(batch_count)
        timing = {
            "queue_ms": round(queue_ms, 3),
            "preprocessing_ms": round(preprocessing_ms, 3),
            "inference_ms": round(inference_ms, 3),
            "total_ms": round(total_ms, 3),
        }
        LOGGER.info(
            "rank query=%r candidate_seed=%d candidates=%d returned=%d "
            "queue_ms=%.3f "
            "preprocessing_ms=%.3f inference_ms=%.3f total_ms=%.3f",
            group.query,
            candidate_seed,
            len(group.products),
            len(results),
            queue_ms,
            preprocessing_ms,
            inference_ms,
            total_ms,
        )
        if self.diagnostics is not None:
            self.log_rank_diagnostics(
                group, candidate_seed, encoded, batch_shapes, quality, results, timing,
                prefix_cache_diagnostics,
            )
        return {
            "mode": "reranked",
            "query": group.query,
            "candidate_seed": candidate_seed,
            "candidate_count": len(group.products),
            "returned_count": len(results),
            "model": self.model_name,
            "results": results,
            "quality": quality,
            "timing": timing,
        }

    def log_rank_diagnostics(
        self,
        group: CandidateGroup,
        candidate_seed: int,
        encoded: list[list[int]],
        batch_shapes: list[tuple[int, int]],
        quality: dict[str, Any] | None,
        results: list[dict[str, Any]],
        timing: dict[str, float],
        prefix_cache: dict[str, Any] | None = None,
    ) -> None:
        assert self.diagnostics is not None and self.prompt_encoding is not None
        pairs = [
            (str(product["product_id"]), product["esci_label"])
            for product in group.products
        ]
        top_labels = [result["esci_label"] for result in results]
        raw_query_variants = sorted({str(product["query"]) for product in group.products})
        recall = {}
        if quality is not None:
            for name, labels in (("direct", DIRECT_RELEVANT), ("broad", BROAD_RELEVANT)):
                relevant = quality[f"{name}_relevant_candidate_count"]
                hits = sum(label in labels for label in top_labels)
                recall[name] = {
                    "relevant_candidates": relevant,
                    "top_k_hits": hits,
                    "recall_ceiling": min(self.top_k, relevant) / relevant if relevant else None,
                }
        encoding = self.prompt_encoding
        prompt_limit = (
            len(encoding.prefix_ids) + len(encoding.instruction_ids)
            + encoding.max_variable_tokens + len(encoding.suffix_ids)
        )
        self.diagnostics.write(
            "rerank",
            query=group.query,
            query_key=normalize_query(group.query),
            raw_query_variants=raw_query_variants,
            raw_query_variant_count=len(raw_query_variants),
            candidate_count=len(pairs),
            unique_product_count=len({product_id for product_id, _ in pairs}),
            candidate_seed=candidate_seed,
            candidate_pool_sha256=fingerprint(sorted(pairs, key=lambda pair: (pair[0], str(pair[1])))),
            candidate_order_sha256=fingerprint(pairs),
            encoded_prompts_sha256=fingerprint(encoded),
            input_tokens=sum(map(len, encoded)),
            padded_token_slots=sum(rows * width for rows, width in batch_shapes),
            prompts_at_token_limit=sum(len(prompt) == prompt_limit for prompt in encoded),
            batch_shapes=batch_shapes,
            prefix_cache=prefix_cache,
            quality=quality,
            recall=recall,
            top_k_results=[
                {key: row[key] for key in ("product_id", "esci_label", "score", "input_position")}
                for row in results
            ],
            timing=timing,
        )


def create_app(service: EsciRankService) -> FastAPI:
    app = FastAPI(title="Qwen ESCI serving lab", version="0.1.0")

    @app.middleware("http")
    async def measure_rank(request: Request, call_next):
        if request.method == "POST" and request.url.path == "/rank":
            service.metrics.requests.inc()
            with service.metrics.request_duration.time():
                try:
                    response = await call_next(request)
                except Exception:
                    if service.diagnostics is not None:
                        service.diagnostics.write("rank_error", status_code=500)
                    raise
            if service.diagnostics is not None and response.status_code >= 400:
                service.diagnostics.write("rank_error", status_code=response.status_code)
            return response
        return await call_next(request)

    @app.get("/metrics", include_in_schema=False)
    async def metrics() -> Response:
        return Response(
            content=generate_latest(service.metrics.registry),
            headers={"Content-Type": CONTENT_TYPE_LATEST},
        )

    @app.get("/queries")
    def queries() -> dict[str, Any]:
        loaded_queries = service.available_queries()
        return {
            "query_count": len(loaded_queries),
            "queries": loaded_queries,
        }

    @app.post("/rank")
    def rank(request: RankRequest) -> dict[str, Any]:
        try:
            return service.rank(request.query)
        except KeyError:
            raise HTTPException(
                status_code=404,
                detail={
                    "message": "Query is not in the startup sample",
                    "available_query_examples": service.available_query_examples(),
                },
            ) from None

    return app


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model-dir",
        type=Path,
        help=(
            "Merged model directory. When omitted, /rank returns shuffled "
            "unranked candidates for API and dataset debugging."
        ),
    )
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument(
        "--prompt-file",
        type=Path,
        help="Defaults to esci_v1.txt beside the merged model directory.",
    )
    parser.add_argument("--query-count", type=int, default=20)
    parser.add_argument("--split", choices=("train", "test"), default="test")
    parser.add_argument(
        "--small-version", action=argparse.BooleanOptionalAction, default=True
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--random-seed",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Use a fresh candidate-order seed for every /rank request.",
    )
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument(
        "--batch-order",
        choices=("candidate", "length"),
        default="candidate",
        help="Group similarly sized encoded prompts within each request with length order.",
    )
    parser.add_argument("--max-length", type=int, default=512)
    parser.add_argument(
        "--prefix-cache",
        choices=PREFIX_CACHE_MODES,
        default="off",
        help="Reuse a request-local Qwen prefix, optionally extending a fixed prefix built at startup.",
    )
    parser.add_argument(
        "--prefix-profile-every", type=int, default=0,
        help="Profile ATen operators during request prefix prefill every N reranks (0 disables it).",
    )
    parser.add_argument(
        "--prefix-profile-trace-dir", type=Path,
        help="Save detailed traces for sampled prefix prefills, including shapes, stacks, and device activity.",
    )
    parser.add_argument(
        "--text-cleaning",
        choices=sorted(TEXT_CLEANING_MODES),
        default="basic_v1",
    )
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--log-level", default="INFO")
    parser.add_argument(
        "--diagnostics-jsonl",
        type=Path,
        help="Append inference diagnostics to this JSONL file.",
    )
    return parser.parse_args()


def resolved_prompt_file(model_dir: Path, configured: Path | None) -> Path:
    if configured is not None:
        return configured
    exported = model_dir.parent / "esci_v1.txt"
    if exported.is_file():
        return exported
    return PROJECT_ROOT / "config" / "prompts" / "esci_v1.txt"


def resolved_merged_model_dir(configured: Path) -> Path:
    """Resolve an exported merged model and reject incomplete downloads."""
    model_dir = configured.expanduser().resolve()
    if (model_dir / "merged").is_dir():
        model_dir = model_dir / "merged"
    if not model_dir.is_dir():
        raise FileNotFoundError(f"Model directory does not exist: {model_dir}")

    required_files = ("config.json", "tokenizer.json", "tokenizer_config.json")
    missing = [name for name in required_files if not (model_dir / name).is_file()]
    has_weights = (model_dir / "model.safetensors").is_file() or (
        model_dir / "model.safetensors.index.json"
    ).is_file()
    if not has_weights:
        missing.append("model.safetensors (or model.safetensors.index.json)")
    if missing:
        raise FileNotFoundError(
            f"Incomplete merged model in {model_dir}; missing: {', '.join(missing)}. "
            "Point --model-dir at the AML trained_model/merged output, not its "
            "adapter directory or an OutputsAndLogs archive."
        )

    tokenizer_file = model_dir / "tokenizer.json"
    with tokenizer_file.open("rb") as handle:
        prefix = handle.read(80)
    if prefix.startswith(b"version https://git-lfs.github.com/spec"):
        raise RuntimeError(
            f"{tokenizer_file} is a Git LFS pointer, not tokenizer data; "
            "download the complete model artifact."
        )
    return model_dir


def main() -> int:
    args = parse_args()
    logging.basicConfig(
        level=getattr(logging, args.log_level.upper(), logging.INFO),
        format="%(asctime)s %(levelname)s %(name)s %(message)s",
    )
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    if args.max_length <= 0 or not 1 <= args.port <= 65_535:
        raise ValueError("max-length must be positive and port must be 1..65535")
    if (
        args.model_dir is not None
        and args.device == "cuda"
        and not torch.cuda.is_available()
    ):
        raise RuntimeError("--device cuda requested, but CUDA is not available")

    if args.random_seed:
        args.seed = random.SystemRandom().getrandbits(32)
        LOGGER.warning(
            "Random startup query-selection seed generated: %d", args.seed
        )

    candidate_groups = load_candidate_groups(
        args.data_dir,
        args.query_count,
        args.split,
        args.small_version,
        args.seed,
        shuffle_candidates=not args.random_seed,
    )

    model_dir = None
    prompt_file = None
    instruction = None
    dtype = None
    if args.model_dir is None:
        service = EsciRankService(
            model=None,
            tokenizer=None,
            device=None,
            prompt_encoding=None,
            candidate_groups=candidate_groups,
            text_cleaning=args.text_cleaning,
            batch_size=args.batch_size,
            top_k=args.top_k,
            model_name=None,
            seed=args.seed,
            random_seed=args.random_seed,
            batch_order=args.batch_order,
            prefix_cache=args.prefix_cache,
            prefix_profile_every=args.prefix_profile_every,
            prefix_profile_trace_dir=args.prefix_profile_trace_dir,
        )
        LOGGER.warning(
            "No --model-dir supplied; /rank will return all shuffled "
            "candidates without scores. Sampled query examples: %s",
            service.available_query_examples(),
        )
    else:
        model_dir = resolved_merged_model_dir(args.model_dir)
        prompt_file = resolved_prompt_file(model_dir, args.prompt_file)
        instruction = prompt_file.read_text(encoding="utf-8").strip()
        device = torch.device(args.device)
        dtype = torch.float16 if device.type == "cuda" else torch.float32
        load_started = time.perf_counter()
        LOGGER.info("Loading merged model from %s onto %s", model_dir, device)
        tokenizer = AutoTokenizer.from_pretrained(
            model_dir, local_files_only=True
        )
        model = AutoModelForCausalLM.from_pretrained(
            model_dir,
            local_files_only=True,
            dtype=dtype,
        )
        model.config.use_cache = False
        model.to(device).eval()
        prompt_encoding = PromptEncoding.build(
            tokenizer, instruction, args.max_length
        )
        service = EsciRankService(
            model=model,
            tokenizer=tokenizer,
            device=device,
            prompt_encoding=prompt_encoding,
            candidate_groups=candidate_groups,
            text_cleaning=args.text_cleaning,
            batch_size=args.batch_size,
            top_k=args.top_k,
            model_name=model_dir.parent.name,
            seed=args.seed,
            random_seed=args.random_seed,
            batch_order=args.batch_order,
            prefix_cache=args.prefix_cache,
            prefix_profile_every=args.prefix_profile_every,
            prefix_profile_trace_dir=args.prefix_profile_trace_dir,
        )
        LOGGER.info(
            "Model ready in %.3f seconds; sampled query examples: %s",
            time.perf_counter() - load_started,
            service.available_query_examples(),
        )
    # One process owns the model. Do not add multiple Uvicorn workers: every
    # worker would independently allocate another full model on the same GPU.
    startup_settings = {
        "mode": "reranked" if model_dir is not None else "candidates_only",
        "requested_query_count": args.query_count,
        "loaded_query_count": len(candidate_groups),
        "loaded_candidate_count": sum(len(group.products) for group in candidate_groups.values()),
        "data_dir": str(args.data_dir.resolve()),
        "split": args.split,
        "locale": "us",
        "small_version": args.small_version,
        "seed": args.seed,
        "random_seed": args.random_seed,
        "model_dir": str(model_dir) if model_dir is not None else None,
        "prompt_file": str(prompt_file.resolve()) if prompt_file is not None else None,
        "prompt_sha256": fingerprint(instruction) if instruction is not None else None,
        "batch_size": service.batch_size,
        "batch_order": service.batch_order,
        "prefix_cache": service.prefix_cache,
        "prefix_profile_every": service.prefix_profile_every,
        "prefix_profile_trace_dir": str(service.prefix_profile_trace_dir.resolve()) if service.prefix_profile_trace_dir else None,
        "prefix_cache_capacity": service.kv_prefix.capacity if service.kv_prefix else None,
        "prefix_batch_cache_rows": service.kv_prefix.batch_capacity if service.kv_prefix else None,
        "global_prefix_tokens": service.kv_prefix.global_tokens if service.kv_prefix else 0,
        "global_prefix_prefill_ms": service.kv_prefix.startup_prefill_ms if service.kv_prefix else None,
        "top_k": service.top_k,
        "max_length": args.max_length,
        "text_cleaning": args.text_cleaning,
        "device": args.device,
        "model_dtype": str(dtype) if dtype is not None else None,
        "host": args.host,
        "port": args.port,
        "workers": 1,
        "log_level": args.log_level.upper(),
        "diagnostics_jsonl": (
            str(args.diagnostics_jsonl.resolve()) if args.diagnostics_jsonl is not None else None
        ),
    }
    if args.diagnostics_jsonl is not None:
        service.diagnostics = ServingDiagnostics(args.diagnostics_jsonl)
    try:
        if service.diagnostics is not None:
            service.diagnostics.write("startup", **startup_settings)
        LOGGER.info("Server initialized: %s", json.dumps(startup_settings, sort_keys=True))
        uvicorn.run(
            create_app(service),
            host=args.host,
            port=args.port,
            log_level=args.log_level.lower(),
            workers=startup_settings["workers"],
        )
    finally:
        if service.diagnostics is not None:
            service.diagnostics.close()
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (FileNotFoundError, RuntimeError, ValueError) as exc:
        LOGGER.error("%s", exc)
        raise SystemExit(2) from exc
