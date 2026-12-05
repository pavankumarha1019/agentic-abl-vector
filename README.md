# Vector Database Query Performance & Indexing Optimizer

An ABL2 project for tuning CPU-based vector search. The local agent benchmarks Flat, IVF, and HNSW, adjusts search settings from measured recall, and validates its recommendation on a held-out query set.

## Run on Windows

Open PowerShell in this folder. If `.venv` is missing, create it with `py -m venv .venv`.

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app.py --server.address=127.0.0.1 --server.port=8501
```

Open [the local dashboard](http://127.0.0.1:8501). Keep Streamlit's terminal running. If port 8501 is in use by another app, use `--server.port=8502`. The local health check is `Invoke-RestMethod http://127.0.0.1:8501/_stcore/health`.

## Run an experiment

1. Set the document count, dimensions, and optimization goal. For a quick three-way demo, choose 1,000 vectors and 32 dimensions.
2. Select **Run optimizer**. The recommendation panel reports recall, latency, throughput, and serialized size, with changes relative to Flat on the same held-out queries.
3. Open **Index comparison** and switch between **Measured values** and **Change vs Flat**. Positive latency and size percentages indicate reductions. Positive throughput percentages indicate gains. Recall change is measured in percentage points.
4. Open **Tuning trials** for the configurations considered and **Agent workflow** for the chronological Observe, Plan, Act, Evaluate, and Refine stages. Hover over an event or expand the written decisions. Select **Download benchmark CSV** to save both query splits and their Flat-relative changes.

| Goal | Ranking on tuning queries |
| --- | --- |
| Balanced | Minimize median latency divided by recall among candidates meeting the target |
| Maximum speed | Minimize median single-query latency among candidates meeting the target |
| Maximum recall | Require 100% recall and use median latency to break ties |

The chosen candidate must meet the target again on held-out queries. If it misses, the agent recommends exact Flat.

## Windows compatibility and backends

| Index | With an importable FAISS build | Built-in backend |
| --- | --- | --- |
| Flat (Exact) | FAISS FlatIP | NumPy exact scan |
| IVF-Flat | FAISS IVF-Flat | NumPy spherical k-means and inverted-list search |
| HNSW | FAISS HNSW-Flat | Python/NumPy layered graph search |

The project works on this Windows 11 x64 machine with CPython 3.14.7 and the built-in backends. The installed FAISS 1.16.0 wheel has the matching `cp314-cp314-win_amd64` tag, but Windows Application Control blocked its unsigned `_swigfaiss.pyd` extension. FAISS also failed under CPython 3.11.9 here. The compatible USearch 2.26.6 wheel installed successfully, and Windows blocked its compiled extension on import as well. The built-in HNSW implementation uses the existing NumPy dependency. The sidebar shows the selected backend. [FAISS wheel metadata](https://pypi.org/project/faiss-cpu/1.16.0/#files) · [USearch wheel metadata](https://pypi.org/project/usearch/2.26.6/#files)

On a machine where the administrator permits a compatible FAISS build, install it optionally with `.\.venv\Scripts\python.exe -m pip install "faiss-cpu>=1.8,<2"`. Check it using `.\.venv\Scripts\python.exe -c "import faiss; print(faiss.__version__, faiss.IndexHNSWFlat)"` and restart Streamlit. For managed devices, administrators can inspect the Code Integrity Operational log, especially block event 3077 and any correlated signing event 3089, to review a specific native build. The current app runs without any policy changes. [Microsoft App Control troubleshooting](https://learn.microsoft.com/en-us/windows/security/application-security/application-control/app-control-for-business/operations/appcontrol-debugging-and-troubleshooting)

## Verification and submission

```powershell
.\.venv\Scripts\python.exe -m pytest -q -rs
.\.venv\Scripts\python.exe -m compileall -q app.py src tests
.\.venv\Scripts\python.exe -m pip check
```

- [Demo guide](DEMO_GUIDE.md)
- [Architecture and metric definitions](architecture.md)
- [Project report and nine ABL2 requirements](report.md)
- [Recorded three-way benchmark data](benchmark_results.csv)
- [Viva questions and answers](VIVA_QA.md)

