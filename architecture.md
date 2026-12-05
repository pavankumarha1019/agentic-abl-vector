# System Architecture

```mermaid
flowchart TD
    UI["Streamlit experiment form"] --> O["Observe workload and split queries"]
    O --> P["Plan recall target and candidate settings"]
    P --> A["Act: build an index or reuse it, then benchmark"]
    A --> E["Evaluate measured recall and latency"]
    E -->|"Another width to try"| T["Refine nprobe or efSearch"]
    T --> A
    E -->|"Tuning complete"| V["Rank on tuning queries and check held-out recall"]
    V --> D["Recommend the validated winner or exact Flat"]
    D --> R["Comparison, Flat-relative gains, event timeline and CSV"]
```

| Component | Responsibility |
| --- | --- |
| `app.py` | Runs the experiment and displays held-out results, Flat-relative changes, tuning trials and chronological workflow events. |
| `src/agent.py` | Plans benchmarks, adjusts search breadth from recall feedback, ranks configurations and records decisions. |
| `src/benchmark.py` | Generates vectors, derives exact reference IDs, selects the backend, and measures index build and search behavior. |
| `src/hnsw.py` | Builds and searches the Python/NumPy HNSW graph when a FAISS HNSW implementation is unavailable. |

## Backends and tuning

Flat scores every normalized vector by inner product. IVF assigns vectors to centroid-based inverted lists and searches the nearest `nprobe` lists. HNSW inserts nodes with randomized levels, links nearby nodes in each layer, and prunes neighbor lists as they grow. Its search descends greedily through the upper layers and explores the base layer with a bounded candidate queue. The NumPy implementation uses nearest-neighbor pruning and `M=16`, `efConstruction=48`. The FAISS implementation uses `M=32`, `efConstruction=80`. Both expose a tunable `efSearch`. [HNSW paper by Malkov and Yashunin](https://arxiv.org/abs/1603.09320)

1. Generate seeded, normalized float32 vectors and independently generated queries. Split queries in half. Compute Flat's exact top-k IDs once per split.
2. Measure Flat. Cap IVF's starting `nlist` at the data count divided by 39, with a minimum of one, and also try half that count when it differs. Start `nprobe` near the square root of `nlist`. Start HNSW `efSearch` at the requested value clamped to the range from `k` to 256 for dashboard inputs.
3. Widen a search that misses the recall target. When a passing width is known, test a midpoint between it and the largest known failing width. Stop at adjacent bounds, the search limit, or five trials for the current build. A search-width change reuses the same built index.
4. Rank the strongest configuration per family on the tuning split. The agent retains the highest-recall configuration for comparison if a family misses the target on all trials. Measure these configurations on the held-out split. Recommend Flat if the provisional winner misses held-out recall.

## Metrics

| Metric | Definition |
| --- | --- |
| Recall@k | Average fraction of Flat's exact top-k IDs recovered per query |
| Median and P95 latency | Median and 95th percentile of individual search durations, after warm-up |
| Batch throughput | Number of queries divided by the median of three batch search durations, after warm-up |
| Serialized size | Actual serialized index bytes, displayed in MiB. NumPy uses an uncompressed NPZ archive containing the data structures for that index. |
| Build time | Duration of construction, training where applicable, and insertion |

Each individual query is also timed three times. FAISS is configured with one OpenMP thread. Timing excludes serialization. Relative metrics use Flat on the same query split. Latency and size reduction are `100 × (Flat − candidate) / Flat`. Throughput gain is `100 × (candidate − Flat) / Flat`. Recall change is `100 × (candidate recall − Flat recall)` in percentage points. Zero-valued baselines have an undefined percentage change.

