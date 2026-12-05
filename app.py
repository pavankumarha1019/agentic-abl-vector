"""Streamlit dashboard for local vector index experiments."""
from dataclasses import asdict

import altair as alt
import pandas as pd
import streamlit as st

from src.agent import GOALS, IndexOptimizerAgent, OptimizationRun
from src.benchmark import FAISS_ERROR, HNSW, REPEATS, BenchmarkResult, generate_vectors, index_backend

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
        baseline = results[0]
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
                **result.improvement_over(baseline),
            })
    return pd.DataFrame(rows).to_csv(index=False).encode("utf-8")


CHANGES = {
    "Median latency reduction (%)": "latency_reduction_pct",
    "P95 latency reduction (%)": "p95_reduction_pct",
    "Throughput gain (%)": "throughput_gain_pct",
    "Size reduction (%)": "size_reduction_pct",
    "Recall change (pp)": "recall_change_pp",
}


def format_change(value: float | None, unit: str = "%") -> str | None:
    if value is None:
        return None
    return f"{value:+.1f}{unit}" if value else f"0.0{unit}"


def show_workflow(run: OptimizationRun) -> None:
    stages = ["Observe", "Plan", "Act", "Evaluate", "Refine"]
    stage_for = {"Measure": "Evaluate", "Decide": "Evaluate", "Validate": "Evaluate",
                 "Guardrail": "Evaluate", "Recommend": "Evaluate", "Availability": "Plan"}
    events = []
    for step, event in enumerate(run.logs, 1):
        action, _, detail = event.partition(" | ")
        events.append({"Step": step, "Stage": stage_for.get(action, action), "Decision": detail})
    st.subheader("How the agent reached its recommendation", anchor=False)
    st.markdown(
        "**Observe → Plan → Act → Evaluate → Refine**  \n"
        "When the agent changes a search setting, it benchmarks again. "
        "The final evaluation uses fresh queries to check the recall target."
    )
    timeline = alt.Chart(pd.DataFrame(events)).mark_circle(size=125).encode(
        x=alt.X("Step:Q", axis=alt.Axis(tickMinStep=1), title="Event order"),
        y=alt.Y("Stage:N", sort=stages, title=None),
        color=alt.Color("Stage:N", sort=stages, legend=None,
                        scale=alt.Scale(domain=stages, range=["#66BBED", "#BCA6F8", "#6FD6AA", "#F1B567", "#EF92B6"])),
        tooltip=["Step:Q", "Stage:N", "Decision:N"],
    ).properties(height=225)
    st.altair_chart(timeline, alt="Chronological agent events across observe, plan, act, evaluate and refine")
    refinements = [e["Decision"] for e in events if e["Stage"] == "Refine"]
    if refinements:
        with st.expander("Read the refinement decisions"):
            for detail in refinements:
                st.markdown(f"- {detail}")
    with st.expander("Read the full execution log"):
        st.code("\n".join(run.logs), language=None, wrap_lines=True)


def show_results(run: OptimizationRun) -> None:
    selected = run.selected
    baseline = run.validation[0]
    change = selected.improvement_over(baseline)
    st.caption(
        f"{run.vectors:,} vectors · {run.dimensions} dimensions · k={run.k} · "
        f"{run.goal} · {run.tuning_queries} tuning / {run.validation_queries} held-out queries"
    )
    with st.container(border=True):
        st.badge("Recommended configuration", icon=":material/task_alt:", color="green")
        st.subheader(f"{selected.index_name} · {selected.backend}", anchor=False)
        st.markdown(run.explanation)

    metrics = st.columns(4)
    metrics[0].metric(f"Recall@{run.k}", f"{selected.recall:.1%}",
                      format_change(change["recall_change_pp"], " pp"), border=True)
    metrics[1].metric("Median latency", f"{selected.latency_ms:.4f} ms",
                      format_change(change["latency_reduction_pct"]), border=True)
    metrics[2].metric("Batch throughput", f"{selected.throughput_qps:,.0f} q/s",
                      format_change(change["throughput_gain_pct"]), border=True)
    metrics[3].metric("Serialized size", f"{selected.memory_mb:.3f} MiB",
                      format_change(change["size_reduction_pct"]), border=True)
    st.caption("Changes compare with Flat on the same held-out queries. A positive percentage means an improvement.")
    if run.hnsw_unavailable:
        st.warning(f"HNSW is unavailable on this runtime. {run.hnsw_unavailable}")

    comparison, tuning, execution = st.tabs(["Index comparison", "Tuning trials", "Agent workflow"])
    result_table = pd.DataFrame(result_row(r) for r in run.validation)
    column_formats = {
        "Recall": st.column_config.NumberColumn(f"Recall@{run.k}", format="percent"),
    }
    for column in ("Median latency (ms)", "P95 latency (ms)", "Size (MiB)", "Build (s)"):
        column_formats[column] = st.column_config.NumberColumn(column, format="%.4f")
    column_formats["Throughput (queries/s)"] = st.column_config.NumberColumn(format="%.0f")

    with comparison:
        st.subheader("Held-out results", anchor=False)
        view = st.segmented_control("Results view", ["Measured values", "Change vs Flat"],
                                    default="Measured values", key="results_view", required=True)
        relative = view == "Change vs Flat"
        if relative:
            relative_rows = []
            for result in run.validation:
                delta = result.improvement_over(baseline)
                relative_rows.append({"Index": result.index_name, "Configuration": result.parameters,
                                      "Backend": result.backend, **{label: delta[key] for label, key in CHANGES.items()}})
            display_table = pd.DataFrame(relative_rows)
            formats = {name: st.column_config.NumberColumn(format="%+.1f") for name in CHANGES}
            chart_options = list(CHANGES)
        else:
            display_table = result_table
            formats = column_formats
            chart_options = ["Median latency (ms)", "Recall", "Throughput (queries/s)", "Size (MiB)"]
        st.dataframe(display_table, hide_index=True, column_config=formats, alt="Held-out metrics by index")
        chart_metric = st.selectbox(
            "Compare metric", chart_options, key="relative_metric" if relative else "comparison_metric",
        )
        metric_format = ".1%" if chart_metric == "Recall" else ("+.1f" if relative else "~g")
        metric_color = alt.Color("Index:N", legend=None)
        if relative:
            metric_color = alt.condition(f"datum[{chart_metric!r}] >= 0", alt.value("#6FD6AA"), alt.value("#F1B567"))
        bars = alt.Chart(display_table).mark_bar(cornerRadiusEnd=5, size=28).encode(
            x=alt.X(field=chart_metric, type="quantitative", axis=alt.Axis(format=metric_format)),
            y=alt.Y("Index:N", sort=None, title=None),
            color=metric_color,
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
        show_workflow(run)

    with st.expander("Benchmark methodology"):
        st.markdown(
            f"Recall@{run.k} is top-{run.k} ID overlap with Flat. Median and P95 latency use individual "
            f"search calls. Batch throughput uses the median time of {REPEATS} timed batch searches after warm-up. "
            "Build time includes construction, training and insertion. Index size is the serialized byte count "
            "reported in MiB. Latency and size gains are reductions relative to Flat. Throughput gain is the "
            "increase relative to Flat. Recall change is reported in percentage points."
        )


with st.sidebar:
    st.header("Experiment")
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
            ef_start = st.slider("Starting HNSW search width", 8, 128, 32, 8, key="ef_start")
        run_requested = st.form_submit_button("Run optimizer", type="primary", width="stretch",
                                              icon=":material/play_arrow:", key="run_optimizer")
    st.caption(f"HNSW backend · {index_backend(HNSW)}")
    if FAISS_ERROR:
        with st.expander("FAISS availability"):
            st.caption(FAISS_ERROR)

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
    overview[2].markdown("**HNSW**\n\nNavigates a layered graph of nearby vectors.")
else:
    show_results(last_run)
