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

    from src.benchmark import HNSW, supported_indexes

    if HNSW not in supported_indexes():
        pytest.skip("FAISS HNSW extension is unavailable")
    vectors, queries = generate_vectors(500, 32)
    result = benchmark(HNSW, vectors, queries, ef_search=48)
    assert result.backend == "FAISS"
    assert result.search_width == 48
    assert 0 < result.recall <= 1
    assert result.index_bytes > vectors.nbytes
    assert result.throughput_qps > 0


def test_invalid_k_is_rejected():
    import pytest

    vectors, queries = generate_vectors(5, 32)
    with pytest.raises(ValueError, match="number of vectors"):
        benchmark("Flat (Exact)", vectors, queries, k=6)
