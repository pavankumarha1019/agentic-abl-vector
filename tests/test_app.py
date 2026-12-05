from pathlib import Path

from streamlit.testing.v1 import AppTest


def test_dashboard_run_and_result_persistence():
    entrypoint = Path(__file__).resolve().parents[1] / "app.py"
    app = AppTest.from_file(entrypoint, default_timeout=30).run()
    assert not app.exception
    app.slider(key="count").set_value(1_000)
    app.button(key="run_optimizer").click().run()
    assert not app.exception
    assert len(app.metric) == 4
    assert len(app.dataframe) == 2
    assert list(app.dataframe[0].value["Index"]) == ["Flat (Exact)", "IVF", "HNSW"]
    assert any("Observe" in item.value and "Refine" in item.value for item in app.markdown)
    assert any("1,000 vectors" in item.value for item in app.caption)
    app.selectbox(key="comparison_metric").set_value("Size (MiB)").run()
    assert not app.exception
    assert len(app.metric) == 4
    assert app.session_state.optimization_run.vectors == 1_000
    app.segmented_control(key="results_view").set_value("Change vs Flat").run()
    assert not app.exception
    table = app.dataframe[0].value
    assert table.iloc[0]["Median latency reduction (%)"] == 0
    assert table.iloc[0]["Throughput gain (%)"] == 0
