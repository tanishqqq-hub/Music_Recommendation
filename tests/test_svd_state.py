# tests/test_svd_state.py
"""Slim SVD persistence round-trip."""

import numpy as np
import pytest
from scipy.sparse import csr_matrix
from sklearn.preprocessing import LabelEncoder

from src.recommenders.matrix_factorization import SVDRecommender


def _tiny_fit() -> SVDRecommender:
    rng = np.random.default_rng(0)
    user_ids = [f"u{i}" for i in range(20)]
    artist_ids = [f"a{i}" for i in range(15)]

    user_enc = LabelEncoder().fit(user_ids)
    artist_enc = LabelEncoder().fit(artist_ids)

    rows = rng.integers(0, 20, size=120)
    cols = rng.integers(0, 15, size=120)
    data = rng.uniform(0.1, 2.0, size=120).astype(np.float32)
    matrix = csr_matrix((data, (rows, cols)), shape=(20, 15))

    interactions = __import__("pandas").DataFrame(
        {
            "user_id": [user_ids[r] for r in rows],
            "artist_name": [artist_ids[c] for c in cols],
            "plays": rng.integers(1, 100, size=120),
        }
    ).drop_duplicates(["user_id", "artist_name"])

    svd = SVDRecommender(n_factors=5)
    svd.fit(matrix, user_enc, artist_enc, interactions)
    return svd


def test_save_load_roundtrip(tmp_path):
    svd = _tiny_fit()
    meta_path = tmp_path / "svd_meta.pkl"
    svd.save_state(meta_path)

    # three files written: meta + two factor arrays
    assert (tmp_path / "svd_meta.pkl").exists()
    assert (tmp_path / "user_factors.npy").exists()
    assert (tmp_path / "artist_factors.npy").exists()

    loaded = SVDRecommender.load_state(meta_path)

    assert loaded.n_factors == svd.n_factors
    assert loaded.user_factors.dtype == np.float32
    assert loaded.artist_factors.dtype == np.float32
    # loaded via mmap — no full-RAM copy at startup
    assert isinstance(loaded.user_factors, np.memmap)
    np.testing.assert_allclose(loaded.user_factors, svd.user_factors, atol=1e-6)
    np.testing.assert_allclose(loaded.artist_factors, svd.artist_factors, atol=1e-6)
    assert loaded.idx_to_artist is loaded.artist_enc.classes_
    # interactions are NOT part of the slim state — caller attaches them
    assert loaded.interactions_df is None


def test_load_rejects_legacy_pickle(tmp_path):
    import pickle

    path = tmp_path / "legacy.pkl"
    with open(path, "wb") as f:
        pickle.dump({"some": "old full-object pickle"}, f)

    with pytest.raises(ValueError, match="format_version"):
        SVDRecommender.load_state(path)


def test_recommend_after_attach(tmp_path):
    svd = _tiny_fit()
    meta_path = tmp_path / "svd_meta.pkl"
    svd.save_state(meta_path)
    loaded = SVDRecommender.load_state(meta_path)
    loaded.interactions_df = svd.interactions_df

    user = loaded.interactions_df["user_id"].iloc[0]
    recs = loaded.recommend(user, k=5, filter_seen=True)
    assert len(recs) == 5
    assert {"artist_name", "svd_score"} <= set(recs.columns)

    # unknown user -> empty frame with expected columns
    empty = loaded.recommend("nope", k=5)
    assert empty.empty
