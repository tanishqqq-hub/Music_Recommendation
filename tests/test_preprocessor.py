# tests/test_preprocessor.py
import numpy as np
import pandas as pd

from src.data.preprocessor import build_interaction_matrix, build_popularity_scores


def _interactions():
    return pd.DataFrame(
        {
            "user_id": ["u1", "u1", "u2", "u2", "u3"],
            "artist_name": ["a", "b", "a", "c", "b"],
            "plays": [10, 5, 1, 20, 7],
        }
    )


def test_build_popularity_scores_ordering():
    pop = build_popularity_scores(_interactions())
    assert list(pop.columns) == [
        "artist_name", "total_plays", "unique_listeners",
        "avg_plays_per_listener", "popularity_score",
    ]
    # most unique listeners first
    assert pop.iloc[0]["artist_name"] in ("a", "b")
    assert pop.iloc[0]["unique_listeners"] == 2
    # scores are rank-normalized into (0, 1]
    assert pop["popularity_score"].max() <= 1.0
    assert pop["popularity_score"].min() > 0.0
    assert pop["popularity_score"].is_monotonic_decreasing


def test_build_interaction_matrix_shapes_and_norm():
    df = _interactions()
    matrix, user_enc, artist_enc = build_interaction_matrix(df)

    assert matrix.shape == (3, 3)  # u1-u3, a-c
    assert len(user_enc.classes_) == 3
    assert len(artist_enc.classes_) == 3

    # each user row is L2-normalized
    row_norms = np.linalg.norm(matrix.toarray(), axis=1)
    np.testing.assert_allclose(row_norms, np.ones(3), atol=1e-6)

    # log1p applied: u1 has plays 10,5 -> log1p values present
    assert matrix.nnz == 5
