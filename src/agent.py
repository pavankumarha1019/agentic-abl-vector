"""Plan, measure, refine and explain a vector index recommendation."""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from math import isqrt

import numpy as np

from .benchmark import (
    FAISS_ERROR,
    FLAT,
    HNSW,
    IVF,
    BenchmarkResult,
    BenchmarkSuite,
    effective_nlist,
    supported_indexes,
)

GOALS = ("Balanced", "Maximum recall", "Maximum speed")
MAX_TRIALS_PER_BUILD = 5


@dataclass(frozen=True)
class OptimizationRun:
    goal: str
    recall_target: float
    vectors: int
    dimensions: int
    k: int
    tuning_queries: int
    validation_queries: int
    trials: tuple[BenchmarkResult, ...]
    validation: tuple[BenchmarkResult, ...]
    selected: BenchmarkResult
    logs: tuple[str, ...]
    explanation: str
    hnsw_unavailable: str | None


class IndexOptimizerAgent:
    """Rules-based feedback loop that uses measured recall to plan its next tool call."""

    def analyze(self, query_limit: str, dataset_size: int) -> str:
        return {
            "Maximum speed": "prioritize latency",
            "Maximum recall": "prioritize recall",
        }.get(query_limit, "balance latency and recall")

    def recommend(self, results: list[BenchmarkResult], objective: str,
                  recall_target: float = 0.75) -> BenchmarkResult:
        if not results:
            raise ValueError("At least one benchmark is required.")
        eligible = [r for r in results if r.recall >= recall_target]
        if not eligible or objective == "prioritize recall":
            return min(eligible or results, key=lambda r: (-r.recall, r.latency_ms, r.index_bytes))
        if objective == "prioritize latency":
            return min(eligible, key=lambda r: (r.latency_ms, -r.recall, r.index_bytes))
        return min(eligible, key=lambda r: (r.latency_ms / max(r.recall, 0.01), r.index_bytes))

    def explain(self, chosen: BenchmarkResult, objective: str) -> str:
        return (
            f"**{chosen.parameters}** recovered {chosen.recall:.1%} of the exact neighbors "
            f"on held-out queries. A typical search took {chosen.latency_ms:.4f} ms."
        )

    def optimize(self, vectors: np.ndarray, queries: np.ndarray, *, goal: str = "Balanced",
                 k: int = 10, recall_target: float = 0.75, nlist: int = 64, ef_start: int = 32,
                 on_event: Callable[[str], None] | None = None) -> OptimizationRun:
        if goal not in GOALS:
            raise ValueError("Choose a supported optimization goal.")
        if not 0 < recall_target <= 1:
            raise ValueError("The recall target must be between 0 and 1.")
        if queries.ndim != 2 or len(queries) < 2:
            raise ValueError("Provide at least two queries for tuning and validation.")

        suite = BenchmarkSuite(vectors, k)
        count, dimensions = vectors.shape
        strategy = self.analyze(goal, count)
        target = 1.0 if goal == "Maximum recall" else recall_target
        logs: list[str] = []
        trials: list[BenchmarkResult] = []

        def log(message: str) -> None:
            logs.append(message)
            if on_event is not None:
                on_event(message)

        split = len(queries) // 2
        log(f"Observe | {count:,} vectors, {dimensions} dimensions, k={k}, "
            f"{split} tuning queries and {len(queries) - split} held-out queries.")
        log(f"Plan | {goal} with a {target:.0%} recall target. "
            "Measure exact search, then refine approximate search widths.")
        tuning = suite.prepare_queries(queries[:split])
        held_out = suite.prepare_queries(queries[split:])

        def measure(name: str, lists: int = 0, width: int = 0) -> BenchmarkResult:
            settings = f" (nlist={lists}, nprobe={width})" if name == IVF else ""
            if name == HNSW:
                settings = f" (efSearch={width})"
            log(f"Act | Benchmark {name}{settings} on the tuning queries.")
            result = suite.measure(name, tuning, lists, width)
            trials.append(result)
            log(f"Measure | {name} ({result.backend}, {result.parameters}) → "
                f"{result.recall:.1%} recall, {result.latency_ms:.4f} ms median latency.")
            return result

        flat = measure(FLAT)
        families = [flat]
        planned = supported_indexes()
        actual_nlist = effective_nlist(nlist, count)
        list_counts = sorted({actual_nlist, max(1, actual_nlist // 2)})
        for lists in list_counts:
            self._refine(IVF, lists, 1, lists, max(1, isqrt(lists)), target, measure, log)
        ivf_trials = [r for r in trials if r.index_name == IVF]
        families.append(self.recommend(ivf_trials, strategy, target))

        reason = None
        if HNSW in planned:
            self._refine(HNSW, 0, k, max(k, 256), ef_start, target, measure, log)
            hnsw_trials = [r for r in trials if r.index_name == HNSW]
            families.append(self.recommend(hnsw_trials, strategy, target))
        else:
            reason = FAISS_ERROR or "This FAISS build does not expose HNSW."
            log(f"Availability | HNSW skipped. {reason}")

        provisional = self.recommend(families, strategy, target)
        if goal == "Maximum recall":
            rule = "The agent looked for full recall and used median search time to break ties."
        elif goal == "Maximum speed":
            rule = "The agent chose the shortest median search time among configurations that met the recall target."
        else:
            rule = ("Among configurations that met the recall target, the agent divided median search time "
                    "by recall and chose the lowest score.")
        log(f"Decide | {rule} Tuning winner is {provisional.index_name} ({provisional.parameters}).")

        validation = []
        for result in families:
            measured = suite.measure(result.index_name, held_out, result.nlist, result.search_width)
            validation.append(measured)
            log(f"Validate | {measured.index_name} ({measured.parameters}) → "
                f"{measured.recall:.1%} held-out recall, {measured.latency_ms:.4f} ms median latency.")

        selected = next(r for r in validation if r.index_name == provisional.index_name)
        if selected.recall < target:
            log(f"Guardrail | {selected.index_name} fell below {target:.0%} held-out recall. "
                "Use exact Flat as the fallback.")
            decision = (f"The tuning winner, {provisional.index_name}, reached {selected.recall:.1%} "
                        f"held-out recall. The agent fell back to Flat to meet the {target:.0%} target.")
            selected = validation[0]
        else:
            decision = (f"{rule} The winner measured {provisional.recall:.1%} recall at "
                        f"{provisional.latency_ms:.4f} ms during tuning and met the {target:.0%} "
                        "recall target on held-out queries.")

        comparison = validation[0] if selected.index_name != FLAT else min(
            validation[1:], key=lambda r: r.latency_ms,
        )
        explanation = (f"{self.explain(selected, strategy)} {decision} "
                       f"For comparison, {comparison.index_name} measured {comparison.latency_ms:.4f} ms "
                       f"median latency and {comparison.recall:.1%} recall on the same held-out queries.")
        log(f"Recommend | {selected.index_name} ({selected.parameters}).")
        return OptimizationRun(goal, target, count, dimensions, k, split, len(queries) - split,
                               tuple(trials), tuple(validation), selected, tuple(logs), explanation, reason)

    @staticmethod
    def _refine(
        name: str, nlist: int, minimum: int, maximum: int, initial: int, target: float,
        measure: Callable[[str, int, int], BenchmarkResult], log: Callable[[str], None],
    ) -> None:
        width = max(minimum, min(maximum, initial))
        failed = minimum - 1
        passed: int | None = None
        for attempt in range(MAX_TRIALS_PER_BUILD):
            result = measure(name, nlist, width)
            if result.recall >= target:
                passed = width
                reason = f"met the {target:.0%} target. A narrower search may reduce latency."
            else:
                failed = width
                reason = f"missed the {target:.0%} target. A wider search can recover more neighbors."

            if attempt + 1 == MAX_TRIALS_PER_BUILD:
                break
            if passed is not None:
                if passed - failed <= 1:
                    break
                next_width = (failed + passed) // 2
            else:
                if width == maximum:
                    break
                next_width = min(maximum, width * 2)

            log(f"Refine | {name} {'nprobe' if name == IVF else 'efSearch'} "
                f"{width} → {next_width}. Recall of {result.recall:.1%} {reason}")
            width = next_width
