"""Streamlit dashboard for local vector index experiments."""
from dataclasses import asdict

import altair as alt
import pandas as pd
import streamlit as st

from src.agent import GOALS, IndexOptimizerAgent, OptimizationRun
from src.benchmark import HNSW, REPEATS, BenchmarkResult, generate_vectors, supported_indexes

st.set_page_config(page_title="Vector Index Optimizer", page_icon=":material/hub:", layout="wide")
st.title("Vector Database Query Performance & Indexing Optimizer")
st.caption("Benchmark cosine-similarity search and tune an index for your workload. Runs locally with synthetic embeddings.")

if "optimization_run" not in st.session_state:
    st.session_state.optimization_run = None


def result_row(result: BenchmarkResult) -> dict:
    return {
        "Index": result.index_name,
        "Configuration": result.parameters,
        "Backend": result.backend,
        "Recall": result.recall,
        "Median latency (ms)": result.latency_ms,
        "P95 latency (ms)": result.p95_ms,
        "Throughput (queries/s)": result.throughput_qps,
        "Size (MiB)": result.memory_mb,
        "Build (s)": result.build_seconds,
    }


def export_results(run: OptimizationRun) -> bytes:
    rows = []
    for split, results in (("Tuning", run.trials), ("Held-out", run.validation)):
        for result in results:
            rows.append({
                "goal": run.goal,
                "recall_target": run.recall_target,
                "vectors": run.vectors,
                "dimensions": run.dimensions,
                "k": run.k,
                "split": split,
                "queries": run.tuning_queries if split == "Tuning" else run.validation_queries,
                "selected": split == "Held-out" and result == run.selected,
                "parameters": result.parameters,
                **asdict(result),
            })
    return pd.DataFrame(rows).to_csv(index=False).encode("utf-8")


def show_results(run: OptimizationRun) -> None:
    selected = run.selected
    st.caption(
        f"{run.vectors:,} vectors · {run.dimensions} dimensions · k={run.k} · "
        f"{run.goal} · {run.tuning_queries} tuning / {run.validation_queries} held-out queries"
    )
    with st.container(border=True):
        st.badge("Recommended configuration", icon=":material/task_alt:", color="green")
        st.subheader(f"{selected.index_name} · {selected.backend}", anchor=False)
        st.markdown(run.explanation)

    metrics = st.columns(4)
    metrics[0].metric(f"Recall@{run.k}", f"{selected.recall:.1%}", border=True)
    metrics[1].metric("Median latency", f"{selected.latency_ms:.4f} ms", border=True)
    metrics[2].metric("Batch throughput", f"{selected.throughput_qps:,.0f} q/s", border=True)
    metrics[3].metric("Serialized size", f"{selected.memory_mb:.3f} MiB", border=True)
    if run.hnsw_unavailable:
        st.warning(f"HNSW is unavailable on this runtime. {run.hnsw_unavailable}")

    comparison, tuning, execution = st.tabs(["Index comparison", "Tuning trials", "Execution log"])
    result_table = pd.DataFrame(result_row(r) for r in run.validation)
    column_formats = {
        "Recall": st.column_config.NumberColumn(f"Recall@{run.k}", format="percent"),
    }
    for column in ("Median latency (ms)", "P95 latency (ms)", "Size (MiB)", "Build (s)"):
        column_formats[column] = st.column_config.NumberColumn(column, format="%.4f")
    column_formats["Throughput (queries/s)"] = st.column_config.NumberColumn(format="%.0f")

    with comparison:
        st.subheader("Held-out results", anchor=False)
        st.dataframe(result_table, hide_index=True, column_config=column_formats, alt="Held-out metrics by index")
        chart_metric = st.selectbox(
            "Compare metric", ["Median latency (ms)", "Recall", "Throughput (queries/s)", "Size (MiB)"],
            key="comparison_metric",
        )
        metric_format = ".1%" if chart_metric == "Recall" else "~g"
        bars = alt.Chart(result_table).mark_bar(cornerRadiusEnd=5, size=28).encode(
            x=alt.X(field=chart_metric, type="quantitative", axis=alt.Axis(format=metric_format)),
            y=alt.Y("Index:N", sort=None, title=None),
            color=alt.Color("Index:N", legend=None),
            tooltip=["Index:N", "Configuration:N", alt.Tooltip(field=chart_metric, type="quantitative",
                                                               format=metric_format)],
        ).properties(height=160)
        st.altair_chart(bars, alt=f"{chart_metric} by index on held-out queries")
        st.download_button("Download benchmark CSV", data=export_results(run), file_name="benchmark_results.csv",
                           mime="text/csv", icon=":material/download:", on_click="ignore", key="download_results")

    with tuning:
        st.subheader("Recall and latency trade-off", anchor=False)
        tuning_table = pd.DataFrame(result_row(r) for r in run.trials)
        points = alt.Chart(tuning_table).mark_circle(size=140, opacity=0.85).encode(
            x=alt.X("Median latency (ms):Q", scale=alt.Scale(zero=False)),
            y=alt.Y("Recall:Q", axis=alt.Axis(format="%"), scale=alt.Scale(domain=[0, 1])),
            color=alt.Color("Index:N", legend=alt.Legend(orient="top")),
            tooltip=["Index:N", "Configuration:N", alt.Tooltip("Recall:Q", format=".1%"),
                     alt.Tooltip("Median latency (ms):Q", format=".4f")],
        )
        target = alt.Chart(pd.DataFrame({"Target": [run.recall_target]})).mark_rule(
            strokeDash=[5, 4], color="#8d9caf",
        ).encode(y="Target:Q", tooltip=[alt.Tooltip("Target:Q", format=".0%")])
        st.altair_chart((points + target).properties(height=300),
                        alt="Recall versus median latency for each tuning trial with the recall target")
        st.dataframe(tuning_table, hide_index=True, column_config=column_formats, alt="Metrics for every tuning trial")

    with execution:
        st.subheader("Agent decisions and tool results", anchor=False)
        st.code("\n".join(run.logs), language=None, wrap_lines=True)

    with st.expander("Benchmark methodology"):
        st.markdown(
            f"Recall@{run.k} is top-{run.k} ID overlap with Flat. Median and P95 latency use individual "
            f"search calls. Batch throughput uses the median time of {REPEATS} timed batch searches after warm-up. "
            "Build time includes construction, training and insertion. Index size is the serialized byte count "
            "reported in MiB. The agent ranks tuning results and checks the selected configuration on held-out queries."
        )


with st.sidebar:
    st.header("Experiment")
    hnsw_supported = HNSW in supported_indexes()
    with st.form("experiment", border=False):
        count = st.slider("Document vectors", 1_000, 20_000, 5_000, 1_000, key="count")
        dimensions = st.select_slider("Embedding dimensions", [32, 64, 128, 256], value=64, key="dimensions")
        goal = st.radio("Optimization goal", GOALS, key="goal")
        with st.expander("Advanced tuning"):
            recall_target = st.slider("Minimum recall (%)", 50, 100, 75, 5, key="recall_target",
                                      help="Maximum recall requires 100%.")
            k = st.slider("Nearest neighbors (k)", 5, 50, 10, 5, key="k")
            nlist = st.slider("Starting IVF list count", 8, 256, 64, 8, key="nlist",
                              help="The agent also tries half the effective list count.")
            ef_start = st.slider("Starting HNSW search width", 8, 128, 32, 8, key="ef_start",
                                 disabled=not hnsw_supported)
        run_requested = st.form_submit_button("Run optimizer", type="primary", width="stretch",
                                              icon=":material/play_arrow:", key="run_optimizer")
    st.caption("HNSW available through FAISS." if hnsw_supported else "HNSW unavailable · Flat and IVF available.")

if run_requested:
    with st.status("Running the optimizer", expanded=False) as status:
        latest = st.empty()
        try:
            vectors, queries = generate_vectors(count, dimensions)
            st.session_state.optimization_run = IndexOptimizerAgent().optimize(
                vectors, queries, goal=goal, k=k, recall_target=recall_target / 100,
                nlist=nlist, ef_start=ef_start, on_event=lambda event: latest.text(event),
            )
        except (ValueError, RuntimeError) as exc:
            status.update(label="Experiment failed", state="error")
            st.error(str(exc))
        else:
            status.update(label="Experiment complete", state="complete")

last_run = st.session_state.optimization_run
if last_run is None:
    st.info("Choose a workload and select **Run optimizer** to measure and compare index configurations.")
    overview = st.columns(3)
    overview[0].markdown("**Flat (Exact)**\n\nScans every vector and establishes the recall baseline.")
    overview[1].markdown("**IVF**\n\nGroups vectors into lists and searches the lists whose centers are closest to the query.")
    overview[2].markdown("**HNSW**\n\nNavigates a layered graph of nearby vectors when FAISS supports it.")
else:
    show_results(last_run)
