"""Prometheus instruments owned by one ESCI serving process."""

from prometheus_client import CollectorRegistry, Counter, Gauge, Histogram


TOKEN_COUNT_BUCKETS = (
    0, 8, 16, 32, 48, 64, 96, 128, 192, 256, 384, 512, 768, 1024, 2048, 4096,
)


class ServingMetrics:
    def __init__(self) -> None:
        self.registry = CollectorRegistry()
        self.requests = Counter(
            "esci_requests_total", "POST /rank requests", registry=self.registry
        )
        self.candidate_pairs = Counter(
            "esci_candidate_pairs_total",
            "Query-product pairs selected by /rank",
            registry=self.registry,
        )
        self.candidates_per_request = Histogram(
            "esci_candidates_per_request",
            "Candidate count per rank request with a matched query",
            buckets=(1, 4, 8, 12, 16, 24, 32, 48, 64, 96, 128, 192, 256, 512),
            registry=self.registry,
        )
        self.input_tokens = Counter(
            "esci_input_tokens_total",
            "Logical non-padding prompt tokens, including cached prefixes",
            registry=self.registry,
        )
        self.padding_tokens = Counter(
            "esci_padding_tokens_total",
            "Padding token slots in submitted model batches",
            registry=self.registry,
        )
        self.batch_padding_fraction = Histogram(
            "esci_batch_padding_fraction",
            "Fraction of token slots occupied by padding in a submitted batch",
            buckets=(0, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1),
            registry=self.registry,
        )
        self.product_prompt_tokens = Histogram(
            "esci_product_prompt_tokens",
            "Full encoded prompt length per submitted product, excluding padding",
            buckets=TOKEN_COUNT_BUCKETS,
            registry=self.registry,
        )
        self.shared_prefix_tokens = Histogram(
            "esci_shared_prefix_tokens",
            "Identical leading token IDs across all prompts in a multi-product batch or request",
            labelnames=("scope",),
            buckets=TOKEN_COUNT_BUCKETS,
            registry=self.registry,
        )
        self.prefix_cache_reused_tokens = Counter(
            "esci_prefix_cache_reused_tokens_total",
            "Logical prompt token positions skipped by KV caching, including startup cache reuse",
            registry=self.registry,
        )
        self.global_prefix_cache_reused_tokens = Counter(
            "esci_global_prefix_cache_reused_tokens_total",
            "Additional prompt token positions skipped by reusing the fixed startup KV prefix",
            registry=self.registry,
        )
        self.prefix_cache_stage_duration = Histogram(
            "esci_prefix_cache_stage_duration_seconds",
            "Elapsed time per cache stage across one rerank request",
            labelnames=("stage",),
            registry=self.registry,
        )
        self.prefix_prefill_profile_duration = Histogram(
            "esci_prefix_prefill_profile_operator_seconds",
            "Sum of self operator times per profiled request prefill",
            labelnames=("activity", "operation"),
            buckets=(0.00001, 0.00005, 0.0001, 0.00025, 0.0005, 0.001, 0.0025, 0.005, 0.01, 0.025, 0.05, 0.1),
            registry=self.registry,
        )
        self.request_duration = Histogram(
            "esci_request_duration_seconds",
            "POST /rank time until the response starts",
            buckets=(0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2, 5, 10, 30, 60, 120),
            registry=self.registry,
        )
        self.tokenization_duration = Histogram(
            "esci_tokenization_duration_seconds",
            "Time to build documents and encode all candidate prompts in a request",
            registry=self.registry,
        )
        self.model_forward_duration = Histogram(
            "esci_model_forward_duration_seconds",
            "Time to score a model batch and transfer scores to the CPU",
            registry=self.registry,
        )
        self.queue_duration = Histogram(
            "esci_queue_duration_seconds",
            "Time a ranking request waits to acquire the model lock",
            buckets=(0.001, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2, 5, 10, 30, 60),
            registry=self.registry,
        )
        self.batch_size = Histogram(
            "esci_batch_size",
            "Number of candidate pairs in each submitted model batch",
            buckets=(1, 2, 4, 8, 16, 24, 32, 48, 64, 96, 128, 256, 512),
            registry=self.registry,
        )
        self.batches_per_request = Histogram(
            "esci_batches_per_request",
            "Completed model forward batches per reranked request",
            buckets=(1, 2, 3, 4, 5, 6, 7, 8, 16, 32, 64),
            registry=self.registry,
        )
        self.queue_depth = Gauge(
            "esci_queue_depth",
            "Ranking requests waiting to acquire the model lock",
            registry=self.registry,
        )
        self.requests_running = Gauge(
            "esci_requests_running",
            "Ranking requests holding the model lock",
            registry=self.registry,
        )
        self.ranking_quality = Histogram(
            "esci_ranking_quality",
            "Per-request ranking quality against labeled ESCI candidates",
            labelnames=("metric", "k"),
            buckets=(0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1),
            registry=self.registry,
        )

    def observe_batch_tokens(self, prompt_lengths: list[int], slots: int) -> None:
        input_tokens = sum(prompt_lengths)
        padding_tokens = slots - input_tokens
        self.input_tokens.inc(input_tokens)
        self.padding_tokens.inc(padding_tokens)
        self.batch_padding_fraction.observe(padding_tokens / slots)
        for length in prompt_lengths:
            self.product_prompt_tokens.observe(length)
