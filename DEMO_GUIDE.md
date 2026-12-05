# Live Demonstration Guide

## Before the demo

1. Open PowerShell in the project folder and run these commands.

   ```powershell
   .\.venv\Scripts\python.exe -m pip install -r requirements.txt
   .\.venv\Scripts\python.exe -m pytest -q -rs
   .\.venv\Scripts\python.exe -m streamlit run app.py --server.address=127.0.0.1 --server.port=8501
   ```

2. Open [the dashboard](http://127.0.0.1:8501). On this computer the sidebar shows **HNSW backend · NumPy**. The HNSW row measures a real layered graph search.
3. Have the [recorded CSV](benchmark_results.csv) and [project report](report.md) available as evidence.

## Five-minute walkthrough

1. **Introduce the use case.** A search feature over embeddings needs quick top-k retrieval with a measurable recall target. Exact Flat supplies the reference answers.
2. **Run all three indexes.** Select 1,000 document vectors, 32 dimensions, and **Balanced**. Keep the default advanced settings. Select **Run optimizer** and allow several seconds for graph construction and measurement.
3. **Explain the recommendation.** Read the selected index and search parameters. In **Index comparison**, show the table of held-out results. Switch to **Change vs Flat** and choose **Median latency reduction (%)**. A positive latency value is a reduction in search time. A negative value means the candidate took longer than Flat. Flat is zero by definition.
4. **Show how the agent adapts.** Open **Agent workflow** and hover over the Observe, Plan, Act, Evaluate, and Refine points. Expand **Read the refinement decisions** and show one measured reason for raising or lowering `nprobe` or `efSearch`. Open **Tuning trials** to see the resulting recall and latency trade-offs.
5. **Change the objective.** Run **Maximum recall**, then show the 100% target in the decision. For a second workload, try 5,000 vectors and 64 dimensions. Use the values from the current run when explaining the winner. Latency and throughput vary with machine load.
6. **Record the outcome.** Select **Download benchmark CSV**. Each row has tuning or held-out measurements, the backend, and its percentage change from Flat on the same query split.

## If startup or native FAISS fails

- If the connection is refused, confirm Streamlit is running. Use `Invoke-RestMethod http://127.0.0.1:8501/_stcore/health` and look for `ok`. If port 8501 is occupied, run on 8502 and use the printed address.
- If the sidebar's **FAISS availability** shows an Application Control error, proceed with the demo. The NumPy backends include all three index families. A successful `import faiss` on an administrator-approved setup enables FAISS automatically after restarting Streamlit.

