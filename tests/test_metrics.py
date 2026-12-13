# tests/test_metrics.py

import pytest

from src.evaluation.metrics import (
    average_precision_at_k,
    catalog_coverage,
    intra_list_diversity,
    ndcg_at_k,
    novelty_score,
    precision_at_k,
    recall_at_k,
    reciprocal_rank,
)

REC = ["a", "b", "c", "d", "e"]


def test_precision_at_k():
    assert precision_at_k(REC, ["b"], 5) == pytest.approx(0.2)
    assert precision_at_k(REC, ["b"], 2) == pytest.approx(0.5)
    assert precision_at_k(REC, ["x"], 5) == 0.0


def test_recall_at_k():
    assert recall_at_k(REC, ["b"], 5) == pytest.approx(1.0)
    assert recall_at_k(REC, ["b", "x"], 5) == pytest.approx(0.5)
    assert recall_at_k(REC, ["x", "y"], 5) == 0.0


def test_average_precision_at_k():
    # one relevant item at rank 2 of k=5 -> AP = 1/2
    assert average_precision_at_k(REC, ["b"], 5) == pytest.approx(0.5)
    assert average_precision_at_k(REC, ["x"], 5) == 0.0


def test_ndcg_at_k_perfect_and_zero():
    # relevant at rank 1 -> ideal
    assert ndcg_at_k(REC, ["a"], 5) == pytest.approx(1.0)
    # relevant at rank 3: DCG = 1/log2(4), IDCG = 1/log2(2) -> 0.5
    assert ndcg_at_k(REC, ["c"], 5) == pytest.approx(0.5)
    assert ndcg_at_k(REC, ["z"], 5) == 0.0


def test_reciprocal_rank():
    assert reciprocal_rank(REC, ["b"]) == pytest.approx(0.5)
    assert reciprocal_rank(REC, ["a"]) == pytest.approx(1.0)
    assert reciprocal_rank(REC, ["z"]) == 0.0


def test_catalog_coverage():
    all_recs = [["a", "b"], ["b", "c"]]
    # unique recommended = 3 of catalog 5
    assert catalog_coverage(all_recs, 5) == pytest.approx(0.6)
    assert catalog_coverage([], 5) == 0.0


def test_intra_list_diversity_bounds():
    # identical vectors -> diversity 0
    lookup = {"a": [1.0, 0.0], "b": [1.0, 0.0]}
    assert intra_list_diversity(["a", "b"], lookup) == pytest.approx(0.0)
    # orthogonal vectors -> cosine 0 -> diversity 1
    lookup = {"a": [1.0, 0.0], "b": [0.0, 1.0]}
    assert intra_list_diversity(["a", "b"], lookup) == pytest.approx(1.0)


def test_novelty_score():
    lookup = {"a": 1.0, "b": 0.0}
    # novelty = 1 - popularity
    assert novelty_score(["a", "b"], lookup) == pytest.approx(0.5)
    # unknown artists get neutral novelty
    assert novelty_score(["z"], lookup) == pytest.approx(0.5)
