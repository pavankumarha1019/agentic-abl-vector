"""Small CPU HNSW index using NumPy scoring and Python priority queues."""
from __future__ import annotations

import io
from heapq import heappop, heappush, heapreplace

import numpy as np

CONNECTIVITY = 16
CONSTRUCTION_WIDTH = 48


class NumpyHNSW:
    """Incrementally construct a layered small-world graph with nearest-neighbor pruning."""

    def __init__(self, vectors: np.ndarray, connectivity: int = CONNECTIVITY,
                 construction_width: int = CONSTRUCTION_WIDTH):
        self.vectors = vectors.copy()
        self.connectivity = connectivity
        self.construction_width = construction_width
        self.ef_search = 32

        rng = np.random.default_rng(42)
        levels = rng.geometric(1.0 - 1.0 / connectivity, size=len(vectors)) - 1
        self.layers: list[dict[int, list[int]]] = [{} for _ in range(int(levels.max()) + 1)]
        self.entry = 0
        self.top_layer = int(levels[0])
        for layer in self.layers[:self.top_layer + 1]:
            layer[0] = []
        for node, level in enumerate(levels[1:], start=1):
            self._insert(node, int(level))

    def _scores(self, query: np.ndarray, ids: list[int]) -> np.ndarray:
        return np.einsum("nd,d->n", self.vectors[ids], query)

    def _search_layer(self, query: np.ndarray, entry: int, layer: dict[int, list[int]],
                      width: int) -> list[tuple[float, int]]:
        score = float(np.dot(query, self.vectors[entry]))
        candidates = [(-score, entry)]
        best = [(score, entry)]
        visited = {entry}
        while candidates:
            negative_score, node = heappop(candidates)
            if len(best) == width and -negative_score < best[0][0]:
                break
            neighbors = [neighbor for neighbor in layer[node] if neighbor not in visited]
            if not neighbors:
                continue
            visited.update(neighbors)
            for neighbor, raw_score in zip(neighbors, self._scores(query, neighbors)):
                score = float(raw_score)
                if len(best) < width:
                    heappush(best, (score, neighbor))
                elif score > best[0][0]:
                    heapreplace(best, (score, neighbor))
                else:
                    continue
                heappush(candidates, (-score, neighbor))
        return sorted(best, reverse=True)

    def _insert(self, node: int, level: int) -> None:
        query = self.vectors[node]
        entry = self.entry
        for layer_id in range(self.top_layer, level, -1):
            entry = self._search_layer(query, entry, self.layers[layer_id], 1)[0][1]

        for layer_id in range(min(level, self.top_layer), -1, -1):
            layer = self.layers[layer_id]
            candidates = self._search_layer(query, entry, layer, self.construction_width)
            layer[node] = [peer for _, peer in candidates[:self.connectivity]]
            limit = 2 * self.connectivity if layer_id == 0 else self.connectivity
            for peer in layer[node]:
                links = layer[peer]
                links.append(node)
                if len(links) > limit:
                    scores = self._scores(self.vectors[peer], links)
                    del links[int(np.argmin(scores))]
            entry = candidates[0][1]

        if level > self.top_layer:
            for layer_id in range(self.top_layer + 1, level + 1):
                self.layers[layer_id][node] = []
            self.entry, self.top_layer = node, level

    def search(self, queries: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
        scores = np.full((len(queries), k), -np.inf, dtype=np.float32)
        ids = np.full(scores.shape, -1, dtype=np.int64)
        for row, query in enumerate(queries):
            entry = self.entry
            for layer_id in range(self.top_layer, 0, -1):
                entry = self._search_layer(query, entry, self.layers[layer_id], 1)[0][1]
            neighbors = self._search_layer(query, entry, self.layers[0], max(k, self.ef_search))[:k]
            for rank, (score, node) in enumerate(neighbors):
                scores[row, rank], ids[row, rank] = score, node
        return scores, ids

    def serialize(self, buffer: io.BytesIO) -> None:
        edges = []
        nodes = []
        degree = []
        layers = [0]
        for layer in self.layers:
            for node, neighbors in layer.items():
                nodes.append(node)
                degree.append(len(neighbors))
                edges.extend(neighbors)
            layers.append(len(nodes))
        np.savez(buffer, vectors=self.vectors, edges=np.asarray(edges, dtype=np.int32),
                 nodes=np.asarray(nodes, dtype=np.int32), degree=np.asarray(degree, dtype=np.int32),
                 layer_offsets=np.asarray(layers, dtype=np.int32), entry=self.entry,
                 connectivity=self.connectivity, construction_width=self.construction_width,
                 ef_search=self.ef_search)

