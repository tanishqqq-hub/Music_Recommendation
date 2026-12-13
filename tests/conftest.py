# tests/conftest.py
"""Shared fixtures: a tiny synthetic artifact set so tests run in
milliseconds without the real 4GB dataset."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml
from sklearn.preprocessing import LabelEncoder

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.api.recommender import RecommenderService  # noqa: E402
from src.recommenders.matrix_factorization import SVDRecommender  # noqa: E402

AUDIO_FEATURES = [
    "danceability", "energy", "loudness", "speechiness",
    "acousticness", "instrumentalness", "liveness", "valence", "tempo",
]

N_USERS = 8
N_ARTISTS = 12
N_FACTORS = 4


def _build_tiny_artifacts(artifacts_dir: Path) -> None:
    rng = np.random.default_rng(42)
    artifacts_dir.mkdir(parents=True, exist_ok=True)

    artist_names = [f"artist_{i}" for i in range(N_ARTISTS)]
    user_ids = [f"user_{i:02d}" for i in range(N_USERS)]

    # --- interactions ---
    rows = [
        {"user_id": u, "artist_name": a, "plays": int(rng.integers(1, 500))}
        for u in user_ids
        for a in rng.choice(artist_names, size=6, replace=False)
    ]
    interactions = pd.DataFrame(rows)
    interactions["plays"] = interactions["plays"].astype(np.int32)
    interactions.to_parquet(artifacts_dir / "interactions.parquet", index=False)

    # --- popularity ---
    pop = (
        interactions.groupby("artist_name")
        .agg(
            total_plays=("plays", "sum"),
            unique_listeners=("user_id", "nunique"),
            avg_plays_per_listener=("plays", "mean"),
        )
        .reset_index()
    )
    pop["popularity_score"] = pop["unique_listeners"].rank() / len(pop)
    pop = pop.sort_values("popularity_score", ascending=False).reset_index(drop=True)
    pop.to_parquet(artifacts_dir / "artist_popularity.parquet", index=False)

    # --- content features (2 artists deliberately without features) ---
    content = pop.copy()
    content["artist_norm"] = content["artist_name"]
    for feat in AUDIO_FEATURES:
        content[feat] = rng.normal(0, 1, len(content)).astype(np.float32)
    content["has_content_features"] = True
    content.loc[content.index[-2:], "has_content_features"] = False
    content.loc[~content["has_content_features"], AUDIO_FEATURES] = np.nan
    content[AUDIO_FEATURES] = content[AUDIO_FEATURES].fillna(0)
    content.to_parquet(artifacts_dir / "content_features.parquet", index=False)

    # --- slim SVD state (meta + float32 factor files) ---
    user_enc = LabelEncoder().fit(user_ids)
    artist_enc = LabelEncoder().fit(artist_names)
    svd = SVDRecommender(n_factors=N_FACTORS)
    svd.n_factors = N_FACTORS
    svd.user_factors = rng.normal(0, 1, (N_USERS, N_FACTORS)).astype(np.float32)
    svd.artist_factors = rng.normal(0, 1, (N_ARTISTS, N_FACTORS)).astype(np.float32)
    svd.user_enc = user_enc
    svd.artist_enc = artist_enc
    svd.is_fitted = True
    svd.save_state(artifacts_dir / "svd_meta.pkl")


@pytest.fixture()
def tiny_service(tmp_path: Path) -> RecommenderService:
    artifacts_dir = tmp_path / "processed"
    _build_tiny_artifacts(artifacts_dir)

    config = {
        "model_version": "test",
        "models": {
            "svd": {"n_factors": N_FACTORS},
            "hybrid": {"w_popularity": 0.1, "w_svd": 0.6, "w_content": 0.3},
        },
        "evaluation": {"k_values": [5, 10]},
        "artifacts": {
            "svd_meta": str(artifacts_dir / "svd_meta.pkl"),
            "artist_popularity": str(artifacts_dir / "artist_popularity.parquet"),
            "content_features": str(artifacts_dir / "content_features.parquet"),
            "interactions": str(artifacts_dir / "interactions.parquet"),
        },
    }
    config_path = tmp_path / "config.yaml"
    config_path.write_text(yaml.safe_dump(config))

    return RecommenderService(config_path=config_path, artifacts_dir=artifacts_dir)


@pytest.fixture()
def api_client(tiny_service):
    """TestClient with the tiny service pre-installed.

    The client is intentionally NOT used as a context manager so the app
    lifespan (which would try to load the real model artifacts) never runs.
    """
    from fastapi.testclient import TestClient

    import src.api.main as api_main

    previous = api_main.service
    api_main.service = tiny_service
    try:
        yield TestClient(api_main.app)
    finally:
        api_main.service = previous
