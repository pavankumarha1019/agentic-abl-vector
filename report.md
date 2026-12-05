# ABL2 Project Report

## Use case and objective

A document-search feature retrieves the top-k nearest embeddings for a query. The engineer needs to choose a vector index and its search settings for the expected workload. The project measures latency, recall, batch throughput and serialized size, then recommends a configuration that matches the selected recall and latency objective.

## Technology and implementation

Python implements the agent and benchmark tools. NumPy generates normalized embeddings and provides Flat and IVF implementations when the FAISS extension is unavailable. FAISS supplies CPU Flat, IVF-Flat and HNSW when supported by the installation. Streamlit, pandas and Altair display the experiment, and pytest verifies benchmark behavior and the application workflow.

The optimizer evaluates an exact baseline, tries IVF list counts, and sets the next `nprobe` or HNSW `efSearch` from observed recall. It ranks the tuning candidates using the selected objective, benchmarks one candidate from each available family on held-out queries, and recommends exact Flat if the provisional winner misses its held-out recall target. The UI records the sequence and explains the selection.

## Experiments

The measurements below were taken on December 5, 2026 on Windows 11 x64 with Python 3.14.7 and NumPy 2.5.5. The installed FAISS 1.16.0 DLL was blocked by Windows Application Control on this host. All recorded Flat and IVF rows use NumPy. HNSW appears as unavailable in the application and has no measurement rows in this dataset.

All scenarios used seed 42, normalized synthetic embeddings and `k=10`. Larger scenarios used 100 tuning and 100 held-out queries. The 1,000-vector scenario used 50 queries per split. Each individual query and each batch was timed three times after warm-up. Starting IVF list count was 64. The CSV includes 43 tuning rows and eight held-out rows. [Recorded benchmark data](benchmark_results.csv)

| Goal and workload | Index and configuration | Recall@10 | Median ms | P95 ms | Batch q/s | Size MiB | Build s |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Balanced, 5,000 × 64, target 75% | **Flat** | 100.0% | 0.0883 | 0.1438 | 12,827 | 1.2210 | 0.00030 |
| | IVF, nlist=32, nprobe=15 | 79.5% | 0.1663 | 0.3944 | 6,774 | 1.2681 | 0.00946 |
| Maximum recall, 10,000 × 128, target 100% | **Flat** | 100.0% | 0.4205 | 1.0445 | 2,061 | 4.8831 | 0.00218 |
| | IVF, nlist=64, nprobe=64 | 100.0% | 0.5750 | 1.1666 | 1,745 | 4.9920 | 0.06138 |
| Maximum speed, 1,000 × 32, target 75% | **Flat** | 100.0% | 0.0398 | 0.0467 | 77,712 | 0.1223 | 0.00002 |
| | IVF, nlist=25, nprobe=9 | 78.2% | 0.1621 | 0.2320 | 9,218 | 0.1341 | 0.00586 |
| Maximum speed, 20,000 × 256, target 50% | **Flat** | 100.0% | 2.1101 | 3.3044 | 401 | 19.5315 | 0.00680 |
| | IVF, nlist=64, nprobe=24 | 59.2% | 5.2885 | 7.4029 | 190 | 19.7480 | 0.15327 |

Bold indicates the recommendation. Values are rounded here. The CSV contains individual configuration measurements with tuning and held-out labels.

## Evaluation

- Flat was selected in all four recorded runs. In Balanced, IVF cleared the 75% recall target, but its median latency was about 1.9 times Flat's. In Maximum Recall, IVF achieved 100% recall by probing all 64 lists.
- In the 1,000-vector workload, Flat also achieved higher batch throughput and had a smaller serialized index. At 20,000 vectors and 256 dimensions with a 50% recall target, IVF's measured 59.2% recall came with higher latency and lower throughput than Flat.
- Each recorded IVF index stored float32 vectors plus IDs, centroids and list offsets. Those structures increased serialized size over Flat. IVF also spent time training its centroids.
- These measurements apply to independent Gaussian vectors and this NumPy implementation on the recorded host. A real embedding distribution, another CPU or the FAISS backend can change the trade-off. The finite search budget explores a subset of possible parameter values. Batch throughput measures local index search, and serialized size measures stored bytes.

## Testing

| Verification | Outcome |
| --- | --- |
| `python -m pytest -q -rs` | 9 passed, 1 skipped. The skip covers the unavailable FAISS HNSW extension. |
| `python -m compileall -q app.py src tests` | Syntax check passed. |
| `python -m pip check` | No broken requirements. |
| Streamlit HTTP verification | Both localhost and 127.0.0.1 health checks on port 8501 returned HTTP 200 and `ok`. A test instance accepted a form submission and returned the recommendation, comparison, tuning view, log and CSV action. |

## ABL2 requirements

| No. | Requirement | Project evidence |
| ---: | --- | --- |
| 1 | Select the use case | Top-k document-embedding retrieval in the project scope. |
| 2 | Define the objective | Choose an index and measurable parameters for the requested recall and latency goal. |
| 3 | Select the technology | Python, FAISS, NumPy, Streamlit, pandas, Altair and pytest. |
| 4 | Develop the agent | The optimizer uses measured feedback, objective-specific rankings and held-out validation. |
| 5 | Add required tools | Workload generation, real index builders, exact reference search and benchmark metrics. |
| 6 | Create a simple interface | Streamlit experiment form, recommendation, chart, tuning trials, log and export. |
| 7 | Test the system | Automated tests, syntax and dependency checks, and a live application run. |
| 8 | Record the results | Four experiments in the table and per-candidate measurements in the CSV. |
| 9 | Evaluate the system | Held-out recall and timing, comparisons across workloads, and documented runtime limits. |
