# tests/test_ranker.py
import pandas as pd
import pytest

from src.recommenders.ranker import RecommendationRanker


def _candidates(names, base_score=0.9):
    return pd.DataFrame(
        {
            "artist_name": names,
            "hybrid_score": [base_score - i * 0.01 for i in range(len(names))],
            "pop_score_norm": [0.5] * len(names),
            "svd_score_norm": [0.5] * len(names),
            "cb_score_norm": [0.5] * len(names),
            "recommendation_source": ["hybrid"] * len(names),
        }
    )


@pytest.fixture()
def ranker():
    popularity = pd.DataFrame(
        {
            "artist_name": ["a", "b", "c"],
            "popularity_score": [1.0, 0.5, 0.0],
            "unique_listeners": [100, 50, 10],
        }
    )
    content = pd.DataFrame(
        {
            "artist_name": ["a", "b", "c"],
            "has_content_features": [True, True, False],
            "danceability": [0.5, 0.1, 0.0],
            "energy": [0.5, 0.1, 0.0],
            "loudness": [0.5, 0.1, 0.0],
            "speechiness": [0.5, 0.1, 0.0],
            "acousticness": [0.5, 0.1, 0.0],
            "instrumentalness": [0.5, 0.1, 0.0],
            "liveness": [0.5, 0.1, 0.0],
            "valence": [0.5, 0.1, 0.0],
            "tempo": [0.5, 0.1, 0.0],
        }
    )
    return RecommendationRanker().fit(popularity, content)


def test_rank_returns_requested_columns(ranker):
    result = ranker.rank(_candidates(["a", "b", "c"]), k=2)
    assert list(result.columns) == [
        "artist_name", "ranked_score", "hybrid_score", "novelty_score"
    ]
    assert len(result) == 2


def test_rank_empty_input(ranker):
    result = ranker.rank(pd.DataFrame(), k=5)
    assert result.empty
    assert "artist_name" in result.columns


def test_rank_dedupes_near_duplicate_names(ranker):
    # case/whitespace variants tokenize identically -> jaccard 1.0 -> one kept
    result = ranker.rank(_candidates(["air", "Air", "beatles"]), k=3)
    assert len(result) == 2
    assert set(result["artist_name"]) == {"air", "beatles"}


def test_rank_diversity_penalizes_similar_vectors(ranker):
    # a and b have identical audio vectors; c has none (treated as dissimilar)
    result = ranker.rank(_candidates(["a", "b", "c"]), k=3, use_novelty=False)
    # MMR must still return all three, with a or c ahead of the redundant b
    names = result["artist_name"].tolist()
    assert len(names) == 3
    assert names[0] in ("a", "c")


def test_novelty_reorders_by_popularity(ranker):
    # identical hybrid scores -> novelty decides: rare artist (c) first
    cands = pd.DataFrame(
        {
            "artist_name": ["a", "b", "c"],
            "hybrid_score": [0.9, 0.9, 0.9],
        }
    )
    result = ranker.rank(cands, k=3, use_diversity=False)
    assert result["artist_name"].iloc[0] == "c"
