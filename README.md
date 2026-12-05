# Vector Database Query Performance & Indexing Optimizer

An ABL2 project for tuning CPU-based vector search. Given a synthetic embedding workload and a recall or latency goal, the local agent benchmarks real indexes, adjusts their parameters from measured recall, and recommends a configuration with a held-out recall check.

## Run on Windows

Open PowerShell in the project folder. The existing workspace already includes `.venv`. For a fresh checkout, first create it with `py -m venv .venv` using a Python version with a FAISS wheel for your platform.

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app.py --server.address=127.0.0.1 --server.port=8501
```

Keep that terminal running and open [the local dashboard](http://127.0.0.1:8501). This also serves [localhost:8501](http://localhost:8501) on systems that resolve localhost to IPv4. If port 8501 is occupied, use `--server.port=8502` and open the URL printed in the terminal. Verify server health with `Invoke-RestMethod http://127.0.0.1:8501/_stcore/health`.

## Run an experiment

1. Set document count, embedding dimensions, and the optimization goal. The defaults are 5,000 vectors, 64 dimensions, and Balanced.
2. Optionally adjust minimum recall, top-k, starting IVF list count, or starting HNSW search width under **Advanced tuning**.
3. Select **Run optimizer**. The recommendation, parameter values, and metrics come from the current experiment.
4. Open **Index comparison** for held-out metrics and CSV export, **Tuning trials** for all benchmarked configurations, and **Execution log** for the agent's decisions.

| Goal | Selection on tuning queries |
| --- | --- |
| Balanced | Minimize median latency divided by recall among configurations meeting the target |
| Maximum speed | Minimize median single-query latency among configurations meeting the target |
| Maximum recall | Maximize recall, use median latency to break ties, and enforce 100% recall |

The agent runs an exact baseline, tries two effective IVF list counts when possible, and adjusts IVF `nprobe` and HNSW `efSearch` based on measured recall. It measures one candidate per family on separate held-out queries. If the tuning winner misses its recall target there, it selects exact Flat. See [architecture.md](architecture.md) for the loop and measurement details.

## Supported indexes

| Index | Runtime |
| --- | --- |
| Flat (Exact) | FAISS when available, NumPy otherwise |
| IVF-Flat | FAISS when available, NumPy spherical k-means and inverted lists otherwise |
| HNSW | FAISS with HNSW support |

An unavailable HNSW backend is shown in the interface and execution log. Windows Application Control blocked the FAISS DLL on the recorded test machine, so its experiments use NumPy Flat and IVF. Full three-way comparison requires an environment that can load FAISS. All data generation, indexing, measurements, and the interface run locally without an API key.

## Verification and submission

```powershell
.\.venv\Scripts\python.exe -m pytest -q -rs
.\.venv\Scripts\python.exe -m compileall -q app.py src tests
.\.venv\Scripts\python.exe -m pip check
```

- [Demo guide](DEMO_GUIDE.md) has the live walkthrough and connection checks.
- [Architecture](architecture.md) describes the agent, tools, and benchmark methodology.
- [Project report](report.md) contains measurements, the evaluation, and the nine ABL2 requirements.
- [Benchmark data](benchmark_results.csv) includes each trial and held-out row from the recorded experiments.
- [Viva questions and answers](VIVA_QA.md) cover the implementation and results.
