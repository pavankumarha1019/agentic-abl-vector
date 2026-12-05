# System Architecture

```mermaid
flowchart TD
    UI["Streamlit experiment form"] --> A["Agent reads workload and goal"]
    A --> G["NumPy normalized embeddings and query split"]
    G --> B["Benchmark tool builds exact ground truth"]
    B --> T["Measure initial Flat, IVF and supported HNSW configurations"]
    T --> O{"More search widths to try?"}
    O -->|"Use measured recall to set the next width"| T
    O -->|Stop| P["Rank candidates on tuning results"]
    P --> V["Benchmark one candidate per family on held-out queries"]
    V --> C{"Winner passes held-out recall target?"}
    C -->|Yes| R["Recommend tuning winner"]
    C -->|No| F["Recommend exact Flat"]
    R --> D["Results, charts, CSV and execution log"]
    F --> D
```

## Components

| Component | Responsibility |
| --- | --- |
| `app.py` | Collects workload settings. Displays the latest completed run, held-out comparison, tuning trials, and execution log. Exports measurements as CSV. |
| `src/agent.py` | Chooses the next benchmark, narrows or widens searches using observed recall, ranks configurations, and records the decision. |
| `src/benchmark.py` | Generates vectors, builds available indexes, derives exact reference IDs, measures each configuration, and computes metrics. |
| `tests/` | Tests benchmark metrics, adaptive decisions, held-out fallback, and the dashboard interaction. |

## Adaptive search

1. Generate a seeded workload of normalized float32 vectors and independently sampled queries. Split queries in half. Compute exact top-k IDs once per split using Flat inner-product search.
2. Measure Flat and plan the approximate searches. For IVF, limit `nlist` to the number of vectors divided by 39, with a minimum of one. Try the effective list count and half of it when they differ. Start `nprobe` near the square root of `nlist`. For HNSW, keep `M=32` and `efConstruction=80` and tune `efSearch` between `k` and 256 for the dashboard inputs.
3. If recall misses the target, increase the search width. When a passing width is known, test the midpoint between the passing width and the largest known failing width. Stop when the bounds are adjacent, the search hits its limit, or five widths have been tested for the current build. Reuse the index when changing only the query-time parameter.
4. Rank one candidate per family with the goal's rule and choose the tuning winner. If a family has no trial meeting the recall target, retain its highest-recall candidate for comparison. Measure these candidates on the held-out split. If the winner misses the target, recommend the exact baseline. Record the capability checks and decisions in the execution log.

## Timing and metrics

- **Recall@k** is the fraction of exact top-k IDs retrieved, averaged across queries. Missing IDs reduce recall.
- **Median and P95 latency** are computed from individual search-call durations after warm-up.
- **Batch throughput** divides the batch query count by the median of three timed batch calls. The benchmark also measures each individual query three times.
- **Index size** is the byte count of the serialized index and is displayed in MiB. FAISS uses its index serialization. The NumPy backend serializes vectors and the data structures needed by the index to an uncompressed NPZ archive.
- **Build time** includes construction, training, and insertion. The build time is shared by trials that reuse an index. FAISS uses one OpenMP thread for the benchmark.

CSV rows have a tuning or held-out label so search decisions and the evaluation can be traced independently. Real application performance depends on the vector distribution, hardware, and query workload.
