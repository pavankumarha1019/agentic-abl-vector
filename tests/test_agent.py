from src.agent import IndexOptimizerAgent
from src.benchmark import BenchmarkResult


def test_agent_balances_latency_and_recall():
    agent = IndexOptimizerAgent()
    results = [
        BenchmarkResult("Flat", 0.50, 1.0, 0.2, 10),
        BenchmarkResult("IVF", 0.20, 0.82, 0.1, 8),
        BenchmarkResult("HNSW", 0.10, 0.78, 0.3, 12),
    ]
    selected = agent.recommend(results, "balance latency and recall")
    assert selected.index_name == "HNSW"


def test_agent_prioritizes_recall():
    agent = IndexOptimizerAgent()
    results = [BenchmarkResult("IVF", 0.2, 0.82, 0.1, 8),
               BenchmarkResult("Flat", 0.5, 1.0, 0.2, 10)]
    selected = agent.recommend(results, "prioritize recall")
    assert selected.index_name == "Flat"



def test_refinement_uses_recall_feedback_to_widen_then_narrow():
    agent = IndexOptimizerAgent()
    widths = []
    logs = []

    def measure(name, lists, width):
        widths.append(width)
        return BenchmarkResult(name, 0.1, 0.9 if width >= 6 else 0.6, 0.1, 1)

    agent._refine("IVF", 16, 1, 16, 4, 0.75, measure, logs.append)
    assert widths == [4, 8, 6, 5]
    assert "missed" in logs[0]
    assert "met" in logs[1]


def test_validation_rejects_a_tuning_winner_below_the_target(monkeypatch):
    import numpy as np

    import src.agent as optimizer
    from src.benchmark import FLAT, IVF

    class Benchmarks:
        def __init__(self, vectors, k):
            self.query_sets = []

        def prepare_queries(self, queries):
            self.query_sets.append(queries)
            return len(self.query_sets)

        def measure(self, name, split, lists, width):
            recall = 1.0 if name == FLAT else (0.85 if split == 1 else 0.65)
            latency = 0.5 if name == FLAT else 0.1
            return BenchmarkResult(name, latency, recall, 0.1, 1, nlist=lists, search_width=width)

    monkeypatch.setattr(optimizer, "BenchmarkSuite", Benchmarks)
    monkeypatch.setattr(optimizer, "supported_indexes", lambda: (FLAT, IVF))
    run = IndexOptimizerAgent().optimize(np.zeros((500, 2)), np.zeros((20, 2)), goal="Maximum speed")
    assert run.selected.index_name == FLAT
    assert run.validation[1].recall == 0.65
    assert any("Guardrail" in event for event in run.logs)
