# Live Demonstration Guide

## Before the demo

1. Open PowerShell in the project folder and run these commands.

   ```powershell
   .\.venv\Scripts\python.exe -m pip install -r requirements.txt
   .\.venv\Scripts\python.exe -m pytest -q -rs
   .\.venv\Scripts\python.exe -m streamlit run app.py --server.address=127.0.0.1 --server.port=8501
   ```

2. Open [the dashboard](http://127.0.0.1:8501). The sidebar shows whether HNSW is available. For a three-way comparison, check that `.\.venv\Scripts\python.exe -c "import faiss; print(faiss.IndexHNSWFlat)"` succeeds on the demo machine.
3. Keep [benchmark_results.csv](benchmark_results.csv) and [report.md](report.md) available as the written record of the earlier experiments.

## Five-minute walkthrough

1. **Introduce the use case.** Explain that a search feature over document embeddings needs fast nearest-neighbor retrieval and a measurable recall target. Flat provides the exact reference.
2. **Run Balanced.** Select 5,000 document vectors, 64 dimensions, Balanced, and leave advanced settings at their defaults. Select **Run optimizer**.
3. **Explain the recommendation.** Read the selected family and parameter values. Compare recall, median latency, batch throughput, and serialized size. Point out P95 and build time in **Index comparison**.
4. **Show the agent adapting.** Open **Tuning trials** and hover over IVF points to read their `nlist` and `nprobe`. In **Execution log**, find a **Refine** entry and read its measured reason for changing width. Show the decision followed by held-out validation.
5. **Change the objective.** Run **Maximum recall** and point out the 100% target. Run **Maximum speed** with 1,000 vectors and 32 dimensions to show how small workloads can favor exact search. Use the measured winner in your explanation.
6. **Record the evidence.** Return to **Index comparison** and select **Download benchmark CSV**. The CSV marks which rows were used for tuning, which were held out, and which was selected.

For the largest recorded experiment, choose 20,000 vectors, 256 dimensions, **Maximum speed**, and set **Minimum recall** to 50%. Use the results to discuss how the amount of search work and the observed benefit depend on the backend and workload.

## If the connection or backend fails

- For a refused connection, confirm the terminal is still running Streamlit. Use `Invoke-RestMethod http://127.0.0.1:8501/_stcore/health` and look for `ok`. Open the IP address if `localhost` resolves differently.
- If port 8501 is in use, rerun the launch command with `--server.port=8502` and use the printed URL.
- If Windows Application Control blocks FAISS, continue the demo with NumPy Flat and IVF. The dashboard displays the HNSW skip reason. Use a machine with a working FAISS installation for three-way measurements.
