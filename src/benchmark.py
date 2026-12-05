"""Build and measure real cosine-similarity vector indexes."""
from __future__ import annotations

import io
import time
from dataclasses import dataclass
from statistics import median
from typing import Any

import numpy as np

from .hnsw import CONNECTIVITY, CONSTRUCTION_WIDTH, NumpyHNSW

try:
    import faiss
except (ImportError, OSError) as exc:
    faiss = None
    FAISS_ERROR = str(exc).splitlines()[-1]
else:
    FAISS_ERROR = None

FLAT, IVF, HNSW = "Flat (Exact)", "IVF", "HNSW"
REPEATS = 3
FAISS_HNSW_M = 32
FAISS_HNSW_CONSTRUCTION_WIDTH = 80


@dataclass(frozen=True)
class BenchmarkResult:
    index_name: str
    latency_ms: float
    recall: float
    build_seconds: float
    memory_mb: float  # Historical field name. Stores serialized size in MiB.
    throughput_qps: float = 0.0
    p95_ms: float = 0.0
    index_bytes: int = 0
    backend: str = ""
    nlist: int = 0
    search_width: int = 0

    @property
    def parameters(self) -> str:
        if self.index_name == IVF:
            return f"nlist={self.nlist}, nprobe={self.search_width}"
        if self.index_name == HNSW:
            connectivity, width = (CONNECTIVITY, CONSTRUCTION_WIDTH) if self.backend == "NumPy" else (
                FAISS_HNSW_M, FAISS_HNSW_CONSTRUCTION_WIDTH,
            )
            return f"M={connectivity}, efConstruction={width}, efSearch={self.search_width}"
        return "Exact scan"

    def improvement_over(self, baseline: BenchmarkResult) -> dict[str, float | None]:
        """Return signed percentage gains, with recall in percentage points."""
        def percent(delta: float, reference: float) -> float | None:
            return 100 * delta / reference if reference > 0 else None

        return {
            "latency_reduction_pct": percent(baseline.latency_ms - self.latency_ms, baseline.latency_ms),
            "p95_reduction_pct": percent(baseline.p95_ms - self.p95_ms, baseline.p95_ms),
            "throughput_gain_pct": percent(self.throughput_qps - baseline.throughput_qps, baseline.throughput_qps),
            "size_reduction_pct": percent(baseline.index_bytes - self.index_bytes, baseline.index_bytes),
            "recall_change_pp": 100 * (self.recall - baseline.recall),
        }


def normalize_rows(vectors: np.ndarray) -> None:
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    np.divide(vectors, np.maximum(norms, 1e-12), out=vectors)


def generate_vectors(count: int, dimensions: int, seed: int = 42) -> tuple[np.ndarray, np.ndarray]:
    """Generate normalized synthetic documents and independently drawn queries."""
    if count < 1 or dimensions < 1:
        raise ValueError("Vector count and dimensions must be positive.")
    rng = np.random.default_rng(seed)
    database = rng.normal(size=(count, dimensions)).astype("float32")
    queries = rng.normal(size=(max(20, min(200, count // 10)), dimensions)).astype("float32")
    normalize_rows(database)
    normalize_rows(queries)
    return database, queries


def _top_k(scores: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
    if k < scores.shape[1]:
        ids = np.argpartition(scores, -k, axis=1)[:, -k:]
        order = np.argsort(-np.take_along_axis(scores, ids, axis=1), axis=1)
        ids = np.take_along_axis(ids, order, axis=1)
    else:
        ids = np.argsort(-scores, axis=1)[:, :k]
    return np.take_along_axis(scores, ids, axis=1), ids


class _NumpyFlat:
    def __init__(self, vectors: np.ndarray):
        self.vectors = vectors.copy()

    def search(self, queries: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
        return _top_k(np.einsum("qd,nd->qn", queries, self.vectors), k)

    def serialize(self, buffer: io.BytesIO) -> None:
        np.savez(buffer, vectors=self.vectors)


class _NumpyIVF:
    """Spherical k-means followed by an exact scan of the probed lists."""
    def __init__(self, vectors: np.ndarray, nlist: int):
        rng = np.random.default_rng(42)
        sample_size = min(len(vectors), max(1024, 12 * nlist))
        sample = vectors[rng.choice(len(vectors), sample_size, replace=False)]
        self.centroids = sample[rng.choice(sample_size, nlist, replace=False)].copy()
        for _ in range(8):
            labels = self._assign(sample)
            sums = np.zeros_like(self.centroids)
            np.add.at(sums, labels, sample)
            occupied = np.bincount(labels, minlength=nlist) > 0
            normalize_rows(sums)
            self.centroids[occupied] = sums[occupied]

        labels = self._assign(vectors)
        self.ids = np.argsort(labels, kind="stable").astype(np.int64)
        self.offsets = np.r_[0, np.bincount(labels, minlength=nlist).cumsum()]
        self.vectors = vectors[self.ids]
        self.nprobe = 1

    def _assign(self, vectors: np.ndarray) -> np.ndarray:
        return np.einsum("nd,ld->nl", vectors, self.centroids).argmax(axis=1)

    def search(self, queries: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
        if self.nprobe == len(self.centroids):
            scores, positions = _top_k(np.einsum("qd,nd->qn", queries, self.vectors), k)
            return scores, self.ids[positions]

        centroid_scores = np.einsum("qd,ld->ql", queries, self.centroids)
        _, lists = _top_k(centroid_scores, self.nprobe)
        found = np.full((len(queries), k), -1, dtype=np.int64)
        scores = np.full(found.shape, -np.inf, dtype=np.float32)
        for row, (query, probes) in enumerate(zip(queries, lists)):
            positions = np.concatenate([
                np.arange(self.offsets[p], self.offsets[p + 1]) for p in probes
            ])
            if positions.size:
                width = min(k, len(positions))
                candidate_scores = np.einsum("d,nd->n", query, self.vectors[positions])
                distances, best = _top_k(candidate_scores[None, :], width)
                scores[row, :width] = distances[0]
                found[row, :width] = self.ids[positions[best[0]]]
        return scores, found

    def serialize(self, buffer: io.BytesIO) -> None:
        np.savez(buffer, vectors=self.vectors, centroids=self.centroids,
                 offsets=self.offsets, ids=self.ids, nprobe=self.nprobe)


def supported_indexes() -> tuple[str, ...]:
    return FLAT, IVF, HNSW


def index_backend(name: str) -> str:
    if faiss is not None:
        required = {
            FLAT: ("IndexFlatIP",),
            IVF: ("IndexFlatIP", "IndexIVFFlat", "METRIC_INNER_PRODUCT"),
            HNSW: ("IndexHNSWFlat", "METRIC_INNER_PRODUCT"),
        }
        if all(hasattr(faiss, attr) for attr in required[name]):
            return "FAISS"
    return "NumPy"


def effective_nlist(nlist: int, count: int) -> int:
    # FAISS recommends at least 39 training points per centroid.
    return max(1, min(nlist, count // 39))


def _set_width(index: Any, name: str, width: int, nlist: int) -> int:
    if name == IVF:
        index.nprobe = max(1, min(width, nlist))
        return index.nprobe
    if name == HNSW:
        if isinstance(index, NumpyHNSW):
            index.ef_search = max(1, width)
            return index.ef_search
        index.hnsw.efSearch = max(1, width)
        return index.hnsw.efSearch
    return 0


def build_index(name: str, vectors: np.ndarray, nlist: int = 64, ef_search: int = 32):
    """Build an index and time its construction, training and insertion."""
    if name not in (FLAT, IVF, HNSW):
        raise ValueError(f"Unknown index: {name}")
    vectors = np.ascontiguousarray(vectors, dtype=np.float32)
    if vectors.ndim != 2 or min(vectors.shape) == 0:
        raise ValueError("Vectors must be a nonempty two-dimensional array.")

    count, dim = vectors.shape
    nlist = effective_nlist(nlist, count)
    if faiss is not None:
        faiss.omp_set_num_threads(1)
    start = time.perf_counter()
    if index_backend(name) == "FAISS":
        assert faiss is not None
        if name == FLAT:
            index = faiss.IndexFlatIP(dim)
        elif name == IVF:
            index = faiss.IndexIVFFlat(faiss.IndexFlatIP(dim), dim, nlist, faiss.METRIC_INNER_PRODUCT)
            index.train(vectors)
        else:
            index = faiss.IndexHNSWFlat(dim, FAISS_HNSW_M, faiss.METRIC_INNER_PRODUCT)
            index.hnsw.efConstruction = FAISS_HNSW_CONSTRUCTION_WIDTH
        index.add(vectors)
    elif name == FLAT:
        index = _NumpyFlat(vectors)
    elif name == IVF:
        index = _NumpyIVF(vectors, nlist)
    else:
        index = NumpyHNSW(vectors)
    seconds = time.perf_counter() - start
    _set_width(index, name, ef_search, nlist)
    return index, seconds


class BenchmarkSuite:
    """Reuse each built index and share an exact reference per query split."""
    def __init__(self, vectors: np.ndarray, k: int):
        self.vectors = np.ascontiguousarray(vectors, dtype=np.float32)
        if self.vectors.ndim != 2 or min(self.vectors.shape) == 0:
            raise ValueError("Vectors must be a nonempty two-dimensional array.")
        if not 1 <= k <= len(self.vectors):
            raise ValueError("k must be between 1 and the number of vectors.")
        self.k = k
        self._indexes: dict[tuple[str, int], tuple[Any, float]] = {}

    def _get_index(self, name: str, nlist: int):
        key = (name, nlist)
        if key not in self._indexes:
            self._indexes[key] = build_index(name, self.vectors, nlist)
        return self._indexes[key]

    def prepare_queries(self, queries: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        queries = np.ascontiguousarray(queries, dtype=np.float32)
        if queries.ndim != 2 or not len(queries) or queries.shape[1] != self.vectors.shape[1]:
            raise ValueError("Provide at least one query with the same dimensions as the vectors.")
        index, _ = self._get_index(FLAT, 0)
        return queries, index.search(queries, self.k)[1]

    def measure(self, name: str, workload: tuple[np.ndarray, np.ndarray],
                nlist: int = 64, search_width: int = 32) -> BenchmarkResult:
        queries, exact_ids = workload
        nlist = effective_nlist(nlist, len(self.vectors)) if name == IVF else 0
        index, seconds = self._get_index(name, nlist)
        if name == HNSW:
            search_width = max(self.k, search_width)
        width = _set_width(index, name, search_width, nlist)
        backend = index_backend(name)

        # Warm both paths. Time the batch separately from the single-request path.
        _, found = index.search(queries, self.k)
        index.search(queries[:1], self.k)
        latencies = []
        batch_times = []
        for _ in range(REPEATS):
            for offset in range(len(queries)):
                query = queries[offset:offset + 1]
                start = time.perf_counter_ns()
                index.search(query, self.k)
                latencies.append(time.perf_counter_ns() - start)
            start = time.perf_counter_ns()
            index.search(queries, self.k)
            batch_times.append(time.perf_counter_ns() - start)

        hits = sum(len(set(exact).intersection(f for f in actual if f >= 0))
                   for exact, actual in zip(exact_ids, found))
        if backend == "FAISS":
            assert faiss is not None
            index_bytes = faiss.serialize_index(index).nbytes
        else:
            with io.BytesIO() as buffer:
                index.serialize(buffer)
                index_bytes = buffer.tell()

        return BenchmarkResult(
            name, median(latencies) / 1e6, hits / (len(queries) * self.k), seconds,
            index_bytes / (1024 ** 2), len(queries) * 1e9 / max(1, median(batch_times)),
            float(np.percentile(latencies, 95) / 1e6), index_bytes, backend, nlist, width,
        )


def benchmark(name: str, vectors: np.ndarray, queries: np.ndarray,
              k: int = 10, nlist: int = 64, ef_search: int = 32) -> BenchmarkResult:
    """Measure a single configuration against exact search."""
    suite = BenchmarkSuite(vectors, k)
    return suite.measure(name, suite.prepare_queries(queries), nlist, ef_search)
