## GPU inference lab

### Goal

Build an end-to-end lab for training, packaging, deploying, and optimizing a small Qwen-based product reranker on Azure ML.

Use the Amazon ESCI dataset, filtered to English. ESCI provides a query, a set of candidate products, and graded relevance labels (`E > S > C > I`). Retrieval is out of scope initially: treat the candidate set supplied by ESCI as the output of an upstream retrieval stage.

The initial model should score each `(query, product)` pair independently. Scores are then used to rank all candidates for a query and evaluate ranking quality, primarily with NDCG.

### Flow

1. ~~Set up AML workspace and T4 GPU compute~~
2. ~~Run a test GPU job~~
3. Prepare project bootstrap/data scripts:
   * ~~Prepare/filter the local ESCI snapshot to English.~~
   * ~~Use a pinned local Qwen3-Reranker-0.6B checkpoint.~~
   * ~~Create an idempotent uploader for versioned AML data/model assets.~~
   * Run the bootstrap and verify the registered assets in the workspace.
4. Fine-tune Qwen for product relevance scoring:
   * ~~Version the v1 ESCI ranking instruction.~~
   * ~~Create a single-T4 LoRA + RankNet training job using query-grouped pairs and the registered inputs.~~
   * Run the initial AML training experiment and inspect its outputs.
5. Evaluate model quality on held-out ESCI queries:
   * ~~Calculate direct (`E/S`) and broad (`E/S/C`) query-grouped Precision@K and Recall@K.~~
   * ~~Calculate graded NDCG@K with `E=3, S=2, C=1, I=0` and retain per-query results.~~
   * Compare the trained model with the unchanged binary-reranker baseline.
6. ~~Package and deploy the trained model using a modern GPU inference runtime.~~
7. Implement simple server and client, establish baseline metrics
   * ~~dedicated T4 GPU enabled VM~~
   * ~~client and server~~
   * ~~basic metrics in Prometheus and Graphana~~
8. Build a C++ traffic generator that simulates production search traffic.
9. Benchmark and optimize inference, including:
   * batching candidates from one query;
      - ~~generic batching was implemented~~
      - we see about 40-50% of queries coming with 2 batches (at 32 max batch size), and we also know that about 20% of items in the batch are padded, so possibly we can try to re-arrange items between the batches first
      - we also see for now that with smaller batch size latency is actually lower for cases where batch size is 16 or 32, the current hypothesis is that it might be related to in-effective batching
      ~~- so, the problem might be because we pad a lot in the batches so overall batching becomes not very effective, so we need probably to try rearange candidates by length to minimize the padding and run experiment if we see if it improves metrics~~
         - we have implemented the more optimimal batching and now 2 should be a default as it shows best latency and throughput results
      ~~- however we also noticed for now that 1000 VS 10000 samples from ESCI performs differently from NDCG and QPS perpective, this needs additional investigation~~
   * continuous batching across queries;
   * shared query-prefix / KV-cache reuse;
      - since we really output only single token as we use QWEN as ranking model, we can't benefit from KV cache for a single query, but we should be able to see gains for same items when we process several of them in the batch related to the same query + prompt
      - we see around shared prefix of 160–200 tokens, so we should try to enable shared prefix optimizations inside the batch first and think about other possible optimizations
      - so we want to implement preallocated memory chunks for the KV prefix cache (here it works only for prefill operation, since the autoregressive part for ranking QWEN doesn't need to product multiple tokens, so we cache KV state for the same token prefix and share across requests)
      - we also want to try optimize this a bit more and see if we there is more room to optimize to keep some versions of cache for multiple prefixes across the requests
         - so ended up woth the setup where KV cache is 2 level for prompt and for query; shared across the batches and requests; what we can try to do more here - check if some products might have also shared starting and this might help to cache even more
         -  Request prefix computed once
                     ↓
            Copy into four preallocated candidate rows
                     ↓
            Batch 1   [Prompt + Query][Product A/B/C/D]
            Batch 2   [Prompt + Query][Product E/F/G/H]
            Batch 3   [Prompt + Query][Product I/J/K/L]
                                    └── Overwrite this region
   * different candidate counts and input lengths;
   * concurrency, throughput, latency, GPU utilization, and memory usage;
   * later, quantization and alternative runtimes.
10. Basic experimentation setup
   * ~~prepare basic logic to run configured experiments, parse logs and compare results~~
11. Infra improvements
   * ~~dev box -> gpu box integration for agentic development~~
      - seems for now agent burns a lot of tokens on deployment of the experiments - need to understand why and prepare infra to offload that

### Main learning objective

Use this project to understand the complete transformer inference lifecycle:

`dataset -> fine-tuning -> evaluation -> model artifact -> GPU serving -> load testing -> inference optimization`

The main focus is not maximizing ESCI ranking quality, but gaining hands-on understanding of transformer GPU inference, prefill/KV-cache behavior, batching, capacity, and serving trade-offs.
