# ABL2 Project Report

## Use case and objective

A document-search feature retrieves the top-k nearest embeddings for a query. The project benchmarks Flat, IVF, and HNSW under the same workload. Its objective is to recommend an index and search parameters that meet a recall target while accounting for query latency. Throughput, serialized index size, and build time help evaluate the result.

## Implementation

The Streamlit dashboard calls a Python agent that observes the workload, plans candidate settings, and benchmarks index configurations. The agent uses recall feedback to adjust IVF `nprobe` and HNSW `efSearch`. It ranks configurations using the selected goal and checks the tuning winner on held-out queries. The interface includes a chronological Observe, Plan, Act, Evaluate, and Refine timeline, as well as a comparison against exact Flat.

The benchmark tool uses normalized float32 vectors, inner product, and the exact Flat top-k as the recall reference. It records median and P95 single-query latency, batch queries per second, serialized bytes, and build time. The three backends measured on this host were NumPy Flat, NumPy IVF, and Python/NumPy HNSW. HNSW incrementally inserts vectors in a hierarchy of proximity graphs and searches it with a tunable candidate queue.

## Windows compatibility findings

The Windows 11 x64 measurement host used CPython 3.14.7 and NumPy 2.5.5. FAISS 1.16.0's installed wheel matches CPython 3.14 and Windows x64. Windows Application Control rejected the unsigned `_swigfaiss.pyd` extension. The separately installed FAISS build on Python 3.11.9 failed at the same import step. USearch 2.26.6 has a matching Windows wheel and installed successfully, then its compiled extension was also blocked at import. The project used its built-in HNSW backend and kept Windows security enabled. [FAISS wheels](https://pypi.org/project/faiss-cpu/1.16.0/#files) · [USearch wheels](https://pypi.org/project/usearch/2.26.6/#files) · [Microsoft App Control diagnostics](https://learn.microsoft.com/en-us/windows/security/application-security/application-control/app-control-for-business/operations/appcontrol-debugging-and-troubleshooting)

## Recorded measurements

These are held-out measurements from December 5, 2026. Every workload used seed 42 and `k=10`. The 1,000-vector case had 50 queries per split. The other cases had 100 per split. The CSV contains 62 tuning rows and 12 held-out rows. Bold denotes the recommendation. Latency gain is the percentage reduction against Flat on the same held-out queries. [Recorded benchmark data](benchmark_results.csv)

| Workload and goal | Index and configuration | Recall@10 | Median ms | P95 ms | Batch q/s | Size MiB | Build s | Latency gain |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1,000 × 32, Speed, 75% target | **Flat** | 100.0% | 0.0478 | 0.0974 | 67,815 | 0.1223 | 0.00002 | 0.0% |
| | IVF, nlist=12, nprobe=5 | 80.8% | 0.2363 | 0.3489 | 7,094 | 0.1325 | 0.00602 | −394.4% |
| | HNSW, efSearch=10 | 81.6% | 0.4637 | 0.8409 | 1,827 | 0.2348 | 0.79335 | −870.2% |
| 5,000 × 64, Balanced, 75% target | **Flat** | 100.0% | 0.1236 | 0.2715 | 10,218 | 1.2210 | 0.00061 | 0.0% |
| | IVF, nlist=64, nprobe=24 | 76.0% | 0.2440 | 0.4892 | 4,400 | 1.2762 | 0.02247 | −97.5% |
| | HNSW, efSearch=36 | 79.5% | 0.8270 | 1.4984 | 983 | 1.7729 | 6.07798 | −569.1% |
| 10,000 × 128, Recall, 100% target | Flat | 100.0% | 0.2933 | 0.5463 | 3,330 | 4.8831 | 0.00122 | 0.0% |
| | **IVF, nlist=64, nprobe=64** | 100.0% | 0.2974 | 0.7433 | 3,424 | 4.9920 | 0.04421 | −1.4% |
| | HNSW, efSearch=256 | 93.6% | 3.9042 | 4.9788 | 245 | 5.9733 | 13.55427 | −1,230.9% |
| 20,000 × 256, Speed, 50% target | **Flat** | 100.0% | 1.7161 | 2.8827 | 576 | 19.5315 | 0.00491 | 0.0% |
| | IVF, nlist=64, nprobe=20 | 50.9% | 3.9390 | 6.0679 | 265 | 19.7480 | 0.13965 | −129.5% |
| | HNSW, efSearch=192 | 56.3% | 3.9680 | 5.3713 | 218 | 21.6781 | 37.21644 | −131.2% |

## Evaluation

- Flat won three of the four tuning decisions. HNSW met the recall target in three held-out workloads and had a longer median search time than Flat in all four. On the 20,000-vector workload, it used 21.6781 MiB of serialized storage and 37.21644 seconds of build time.
- IVF won the maximum-recall case by meeting the 100% tuning target and winning the timing tie-break. It searched all 64 lists and retained 100% held-out recall. Its measured held-out median was 1.4% slower than Flat, while batch throughput was 2.8% higher. The agent validates the tuning winner's recall and displays both held-out timings.
- The experiments measure the specific local implementations. Python graph traversal adds overhead, and independent Gaussian vectors present different search conditions from real document embeddings. Timing depends on machine load, and the finite tuning budget samples a subset of possible configurations.

## Verification

The automated suite recorded 11 passes and one skip for the unavailable native FAISS path. The tests exercised the NumPy HNSW graph, its response to search width changes, the Flat-relative formulas, the dashboard workflow, and fallback to Flat if held-out recall misses the target. Syntax and dependency checks passed. A fresh Streamlit test instance verified a live three-way run, **Change vs Flat**, the agent timeline, and the export action.

## ABL2 requirements

| No. | Requirement | Project evidence |
| ---: | --- | --- |
| 1 | Select the use case | Top-k document-embedding retrieval. |
| 2 | Define the objective | Select an index and settings for a recall and latency goal. |
| 3 | Select the technology | Python, NumPy, optional FAISS, Streamlit, pandas, Altair, and pytest. |
| 4 | Develop the agent | Measured feedback, bounded refinement, and held-out validation. |
| 5 | Add required tools | Workload generation, Flat, IVF and HNSW builders, reference search, and benchmarking. |
| 6 | Create a simple interface | Experiment form, results and baseline comparison, tuning chart, and workflow timeline. |
| 7 | Test the system | Automated tests and live Streamlit interaction. |
| 8 | Record the results | Four recorded workloads with three indexes per workload in the report and CSV. |
| 9 | Evaluate the system | Held-out comparisons, measured trade-offs, and backend limitations. |

