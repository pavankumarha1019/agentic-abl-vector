import numpy as np

from src.benchmark import benchmark, generate_vectors


def test_generated_vectors_are_normalized():
    vectors, queries = generate_vectors(500, 32)
    assert vectors.shape == (500, 32)
    norms = np.linalg.norm(vectors, axis=1)
    assert np.allclose(norms, 1.0)


def test_flat_benchmark_metrics_are_valid():
    vectors, queries = generate_vectors(500, 32)
    result = benchmark("Flat (Exact)", vectors, queries)
    assert result.recall >= 0.99
    assert result.latency_ms >= 0
    assert result.build_seconds >= 0



def test_ivf_measures_real_inverted_lists_without_faiss(monkeypatch):
    import src.benchmark as tools

    monkeypatch.setattr(tools, "faiss", None)
    vectors, queries = generate_vectors(500, 32)
    narrow = benchmark("IVF", vectors, queries, nlist=8, ef_search=1)
    full = benchmark("IVF", vectors, queries, nlist=8, ef_search=8)
    flat = benchmark("Flat (Exact)", vectors, queries)
    assert narrow.backend == full.backend == flat.backend == "NumPy"
    assert 0 < narrow.recall < full.recall == 1
    assert full.nlist == full.search_width == 8
    assert full.index_bytes > flat.index_bytes > vectors.nbytes
    assert 0 < full.latency_ms <= full.p95_ms
    assert full.throughput_qps > 0


def test_faiss_hnsw_benchmark_when_supported():
    import pytest

    from src.benchmark import HNSW, index_backend

    if index_backend(HNSW) != "FAISS":
        pytest.skip("FAISS HNSW extension is unavailable")
    vectors, queries = generate_vectors(500, 32)
    result = benchmark(HNSW, vectors, queries, ef_search=48)
    assert result.backend == "FAISS"
    assert result.search_width == 48
    assert 0 < result.recall <= 1
    assert result.index_bytes > vectors.nbytes
    assert result.throughput_qps > 0


def test_numpy_hnsw_uses_a_layered_graph_and_tunable_search(monkeypatch):
    import src.benchmark as tools
    from src.hnsw import NumpyHNSW

    monkeypatch.setattr(tools, "faiss", None)
    vectors, queries = generate_vectors(400, 32)
    suite = tools.BenchmarkSuite(vectors, 10)
    workload = suite.prepare_queries(queries)
    narrow = suite.measure(tools.HNSW, workload, search_width=10)
    wide = suite.measure(tools.HNSW, workload, search_width=80)
    index, _ = suite._get_index(tools.HNSW, 0)
    assert isinstance(index, NumpyHNSW)
    assert index.top_layer > 0
    assert len(index.layers[0]) == len(vectors)
    assert index.layers[1].keys() < index.layers[0].keys()
    assert max(map(len, index.layers[0].values())) <= 2 * index.connectivity
    assert narrow.backend == wide.backend == "NumPy"
    assert 0 < narrow.recall < wide.recall <= 1
    assert wide.recall >= 0.95
    assert wide.index_bytes > vectors.nbytes
    assert wide.throughput_qps > 0


def test_baseline_gains_report_the_expected_signs_and_units():
    from src.benchmark import BenchmarkResult

    flat = BenchmarkResult("Flat", 2, 1, 0.1, 1, throughput_qps=100, p95_ms=4, index_bytes=100)
    result = BenchmarkResult("IVF", 1, 0.75, 0.1, 2, throughput_qps=150, p95_ms=5, index_bytes=200)
    assert result.improvement_over(flat) == {
        "latency_reduction_pct": 50, "p95_reduction_pct": -25, "throughput_gain_pct": 50,
        "size_reduction_pct": -100, "recall_change_pp": -25,
    }
    empty = BenchmarkResult("Flat", 0, 1, 0, 0)
    assert result.improvement_over(empty)["latency_reduction_pct"] is None


def test_invalid_k_is_rejected():
    import pytest

    vectors, queries = generate_vectors(5, 32)
    with pytest.raises(ValueError, match="number of vectors"):
        benchmark("Flat (Exact)", vectors, queries, k=6)
