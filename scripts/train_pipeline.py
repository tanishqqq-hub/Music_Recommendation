#!/usr/bin/env python
"""
End-to-end training pipeline for Musify.

Reproduces the full artifact set from raw data (previously only available
as a sequence of notebooks):

    raw Last.fm + Spotify  →  sampled interactions  →  popularity/content
    features  →  sparse matrix + encoders  →  SVD  →  slim inference bundle

At the end it packages the slim inference bundle used by the API:

    artifacts/musify-artifacts-<version>.tar.gz

Usage (from the repository root):

    python scripts/train_pipeline.py                # train + package bundle
    python scripts/train_pipeline.py --no-eval       # skip evaluation stage
    python scripts/train_pipeline.py --eval-users 500

The API downloads this bundle via ARTIFACTS_URL when artifacts are missing.
"""

from __future__ import annotations

import argparse
import hashlib
import pickle
import sys
import tarfile
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.features import build_content_features
from src.data.loader import load_lastfm_interactions, load_spotify_tracks
from src.data.preprocessor import build_interaction_matrix, build_popularity_scores
from src.data.sampler import stratified_sample_users
from src.evaluation.evaluator import (
    create_leave_one_out_split,
    evaluate_recommender,
)
from src.recommenders.content_based import ContentBasedRecommender
from src.recommenders.hybrid import HybridRecommender
from src.recommenders.matrix_factorization import SVDRecommender
from src.recommenders.popularity import PopularityRecommender
from src.recommenders.ranker import RecommendationRanker

# Files the API needs at inference time (the slim bundle)
BUNDLE_FILES = [
    "svd_meta.pkl",
    "user_factors.npy",
    "artist_factors.npy",
    "artist_popularity.parquet",
    "content_features.parquet",
    "interactions.parquet",
]


def log(message: str) -> None:
    print(f"\n{'=' * 60}\n{message}\n{'=' * 60}", flush=True)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def stage_prepare_data(config: dict) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load raw data, clean, sample users, build popularity + content features."""
    log("Stage 1/5 — Load & prepare data")

    data_cfg = config["data"]
    processed_dir = PROJECT_ROOT / "data" / "processed"
    processed_dir.mkdir(parents=True, exist_ok=True)

    lastfm_path = PROJECT_ROOT / data_cfg["lastfm_interactions"]
    spotify_path = PROJECT_ROOT / data_cfg["spotify_tracks"]

    t0 = time.time()
    interactions_raw = load_lastfm_interactions(str(lastfm_path))
    print(f"Loaded {len(interactions_raw):,} raw interactions "
          f"({time.time() - t0:.1f}s)")

    # Aggregate duplicate (user, artist) pairs
    interactions_raw = (
        interactions_raw.groupby(["user_id", "artist_name"], as_index=False)["plays"].sum()
    )
    interactions_raw = interactions_raw[interactions_raw["plays"] > 0]

    # Stratified user sample (preserves activity distribution)
    interactions = stratified_sample_users(
        interactions_raw,
        n_samples=data_cfg["sample_size"],
        random_seed=data_cfg["random_seed"],
    )
    # int32 is plenty for play counts and halves the column's memory
    interactions["plays"] = interactions["plays"].astype(np.int32)
    print(f"Sampled interactions: {len(interactions):,} | "
          f"users: {interactions['user_id'].nunique():,} | "
          f"artists: {interactions['artist_name'].nunique():,}")

    interactions.to_parquet(processed_dir / "interactions.parquet", index=False)

    # Popularity table
    popularity_df = build_popularity_scores(interactions)
    popularity_df.to_parquet(processed_dir / "artist_popularity.parquet", index=False)
    print(f"Popularity table: {popularity_df.shape}")

    # Content features (Spotify audio features matched by artist name)
    tracks_df = load_spotify_tracks(str(spotify_path))
    tracks_df.to_parquet(processed_dir / "tracks.parquet", index=False)
    content_df, _scaler = build_content_features(tracks_df, popularity_df)
    content_df.to_parquet(processed_dir / "content_features.parquet", index=False)
    matched = int(content_df["has_content_features"].sum())
    print(f"Content features: {content_df.shape} ({matched:,} artists matched)")

    return interactions, popularity_df, content_df


def stage_fit_svd(interactions: pd.DataFrame, config: dict) -> SVDRecommender:
    """Build sparse matrix, fit truncated SVD, persist slim state."""
    log("Stage 2/5 — Matrix factorization (truncated SVD)")

    processed_dir = PROJECT_ROOT / "data" / "processed"
    n_factors = config["models"]["svd"]["n_factors"]

    matrix, user_enc, artist_enc = build_interaction_matrix(interactions)
    print(f"Interaction matrix: {matrix.shape}, nnz={matrix.nnz:,}")

    from scipy.sparse import save_npz

    save_npz(processed_dir / "interaction_matrix.npz", matrix)
    with open(processed_dir / "user_encoder.pkl", "wb") as f:
        pickle.dump(user_enc, f)
    with open(processed_dir / "artist_encoder.pkl", "wb") as f:
        pickle.dump(artist_enc, f)

    svd_rec = SVDRecommender(n_factors=n_factors)
    svd_rec.fit(matrix, user_enc, artist_enc, interactions)

    # Slim state: float32 mmap factors (user_factors.npy / artist_factors.npy)
    # + svd_meta.pkl — consumed by the API, no giant pickles
    svd_rec.save_state(processed_dir / "svd_meta.pkl")
    bundle_size = sum(
        (processed_dir / n).stat().st_size
        for n in ("svd_meta.pkl", "user_factors.npy", "artist_factors.npy")
    )
    print(f"Saved slim SVD state ({bundle_size / 1e6:.1f} MB)")

    return svd_rec


def stage_fit_engines(
    interactions: pd.DataFrame,
    popularity_df: pd.DataFrame,
    content_df: pd.DataFrame,
    svd_rec: SVDRecommender,
    config: dict,
):
    """Fit content-based, popularity, hybrid and ranker in memory."""
    log("Stage 3/5 — Content-based, hybrid & re-ranking engines")

    hybrid_cfg = config["models"]["hybrid"]

    cb_rec = ContentBasedRecommender().fit(content_df, interactions)
    pop_rec = PopularityRecommender().fit(popularity_df, interactions)
    hybrid_rec = HybridRecommender(
        w_popularity=hybrid_cfg["w_popularity"],
        w_svd=hybrid_cfg["w_svd"],
        w_content=hybrid_cfg["w_content"],
    ).fit(pop_rec, svd_rec, cb_rec)
    ranker = RecommendationRanker().fit(popularity_df, content_df)

    # Sanity check — one hybrid recommendation end to end
    sample_user = interactions["user_id"].iloc[0]
    candidates = hybrid_rec.recommend(user_id=sample_user, k=50, candidate_pool=100)
    ranked = ranker.rank(candidates, k=10)
    print(f"Sanity check for user {sample_user}:")
    print("  " + ", ".join(ranked["artist_name"].head(5)))

    return cb_rec, pop_rec, hybrid_rec, ranker


def stage_evaluate(
    interactions: pd.DataFrame,
    popularity_df: pd.DataFrame,
    content_df: pd.DataFrame,
    hybrid_rec: HybridRecommender,
    ranker: RecommendationRanker,
    svd_rec: SVDRecommender,
    config: dict,
    n_users: int,
) -> None:
    log("Stage 4/5 — Offline evaluation (leave-one-out)")

    train_df, test_df = create_leave_one_out_split(
        interactions, min_interactions=20,
        random_seed=config["data"]["random_seed"],
    )

    # Leave-one-out protocol: engines must NOT filter the held-out test item
    # as "seen" — swap their shared history to the train split for the eval
    # (the test item is excluded from train_df), then restore afterwards.
    engines_with_history = [
        hybrid_rec.pop_rec, hybrid_rec.svd_rec, hybrid_rec.cb_rec,
    ]
    saved_history = [e.interactions_df for e in engines_with_history]
    for e in engines_with_history:
        e.interactions_df = train_df

    def recommend_hybrid(user_id, k):
        candidates = hybrid_rec.recommend(user_id=user_id, k=50, candidate_pool=100)
        ranked = ranker.rank(candidates, k=k)
        return ranked["artist_name"].tolist()

    def recommend_svd(user_id, k):
        return svd_rec.recommend(user_id, k=k, filter_seen=True)["artist_name"].tolist()

    engines = {"Hybrid": recommend_hybrid, "SVD": recommend_svd}
    k_values = config["evaluation"]["k_values"]

    try:
        for name, fn in engines.items():
            results = evaluate_recommender(
                recommend_fn=fn,
                test_df=test_df,
                popularity_df=popularity_df,
                content_df=content_df,
                k_values=k_values,
                n_users=n_users,
                random_seed=config["data"]["random_seed"],
            )
            if results.empty:
                print(f"{name}: no users evaluated")
                continue
            print(f"\n--- {name} ---")
            print(results.to_string(index=False))
    finally:
        for e, ref in zip(engines_with_history, saved_history):
            e.interactions_df = ref


def stage_package(config: dict) -> Path:
    """Tar the slim inference bundle + write SHA256 checksums."""
    log("Stage 5/5 — Package slim inference bundle")

    processed_dir = PROJECT_ROOT / "data" / "processed"
    artifacts_dir = PROJECT_ROOT / "artifacts"
    artifacts_dir.mkdir(exist_ok=True)

    version = str(config.get("model_version", "v1.0")).lstrip("v")
    bundle_path = artifacts_dir / f"musify-artifacts-v{version}.tar.gz"

    missing = [n for n in BUNDLE_FILES if not (processed_dir / n).exists()]
    if missing:
        raise FileNotFoundError(f"Cannot package bundle, missing: {missing}")

    with tarfile.open(bundle_path, "w:gz") as tar:
        for name in BUNDLE_FILES:
            tar.add(processed_dir / name, arcname=name)

    checksum = sha256_file(bundle_path)
    checksum_path = artifacts_dir / "SHA256SUMS.txt"
    checksum_path.write_text(f"{checksum}  {bundle_path.name}\n")

    size_mb = bundle_path.stat().st_size / 1e6
    print(f"Bundle:   {bundle_path}")
    print(f"Size:     {size_mb:.1f} MB")
    print(f"SHA-256:  {checksum}")
    print(f"Checksum: {checksum_path}")
    return bundle_path


def main() -> int:
    parser = argparse.ArgumentParser(description="Musify training pipeline")
    parser.add_argument("--no-eval", action="store_true",
                        help="Skip the offline evaluation stage")
    parser.add_argument("--eval-users", type=int, default=300,
                        help="Number of users to sample for evaluation")
    args = parser.parse_args()

    started = time.time()
    with open(PROJECT_ROOT / "configs" / "config.yaml") as f:
        config = yaml.safe_load(f)

    interactions, popularity_df, content_df = stage_prepare_data(config)
    svd_rec = stage_fit_svd(interactions, config)
    _cb, _pop, hybrid_rec, ranker = stage_fit_engines(
        interactions, popularity_df, content_df, svd_rec, config
    )

    if not args.no_eval:
        stage_evaluate(
            interactions, popularity_df, content_df,
            hybrid_rec, ranker, svd_rec, config, args.eval_users,
        )

    stage_package(config)
    print(f"\nDone in {(time.time() - started) / 60:.1f} minutes.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
