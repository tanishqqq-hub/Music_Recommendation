# src/api/recommender.py

import gc
import logging
import os
import shutil
import tarfile
import tempfile
import urllib.request
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import yaml

from src.recommenders.content_based import ContentBasedRecommender
from src.recommenders.hybrid import HybridRecommender
from src.recommenders.matrix_factorization import SVDRecommender
from src.recommenders.popularity import PopularityRecommender
from src.recommenders.ranker import RecommendationRanker

logger = logging.getLogger(__name__)

# Files the API needs to serve requests (the slim inference bundle)
REQUIRED_ARTIFACTS = [
    "svd_meta.pkl",
    "user_factors.npy",
    "artist_factors.npy",
    "artist_popularity.parquet",
    "content_features.parquet",
    "interactions.parquet",
]


class RecommenderService:
    """
    Loads all fitted recommender artifacts at startup.
    Exposes inference methods for each endpoint.
    Single instance shared across all API requests.

    Artifacts are the slim inference bundle (see scripts/train_pipeline.py).
    If they are missing locally, they are downloaded once from ARTIFACTS_URL
    (a tar.gz hosted e.g. as a GitHub Release asset).
    """

    def __init__(
        self,
        config_path: str | Path | None = None,
        artifacts_dir: str | Path | None = None,
        artifacts_url: str | None = None,
    ):
        if config_path is None:
            config_path = Path(__file__).resolve().parents[2] / "configs" / "config.yaml"
        self.config_path = Path(config_path).expanduser().resolve()

        with open(self.config_path) as f:
            self.config = yaml.safe_load(f)

        project_root = self.config_path.parent.parent
        self.artifacts_dir = (
            Path(artifacts_dir)
            if artifacts_dir is not None
            else project_root / "data" / "processed"
        )
        self.artifacts_url = artifacts_url or os.getenv("ARTIFACTS_URL")

        self._ensure_artifacts()
        self._load_artifacts()

    # ------------------------------------------------------------------
    # Artifact acquisition
    # ------------------------------------------------------------------

    def _ensure_artifacts(self) -> None:
        """Download the slim artifact bundle if it is not present locally."""
        missing = [
            name for name in REQUIRED_ARTIFACTS
            if not (self.artifacts_dir / name).exists()
        ]
        if not missing:
            return

        if not self.artifacts_url:
            raise FileNotFoundError(
                f"Missing artifacts {missing} in {self.artifacts_dir} and "
                "ARTIFACTS_URL is not set. Either run "
                "`python scripts/train_pipeline.py` to train models locally, "
                "or set ARTIFACTS_URL to the model bundle download URL."
            )

        logger.info("Downloading model artifacts from %s ...", self.artifacts_url)
        self.artifacts_dir.mkdir(parents=True, exist_ok=True)

        expected_sha256 = os.getenv("ARTIFACTS_SHA256", "").strip().lower()

        with tempfile.TemporaryDirectory() as tmp:
            archive_path = Path(tmp) / "artifacts.tar.gz"
            self._download(self.artifacts_url, archive_path)

            if expected_sha256:
                actual = self._sha256(archive_path)
                if actual != expected_sha256:
                    raise ValueError(
                        f"Artifact checksum mismatch: expected {expected_sha256}, "
                        f"got {actual}"
                    )

            self._safe_extract(archive_path, self.artifacts_dir)

        still_missing = [
            name for name in REQUIRED_ARTIFACTS
            if not (self.artifacts_dir / name).exists()
        ]
        if still_missing:
            raise FileNotFoundError(
                f"Artifact bundle {self.artifacts_url} did not contain {still_missing}"
            )
        logger.info("Artifacts ready in %s", self.artifacts_dir)

    @staticmethod
    def _download(url: str, dest: Path) -> None:
        request = urllib.request.Request(url, headers={"User-Agent": "musify-api/1.0"})
        with urllib.request.urlopen(request, timeout=120) as response, open(dest, "wb") as out:
            shutil.copyfileobj(response, out)

    @staticmethod
    def _sha256(path: Path) -> str:
        import hashlib

        digest = hashlib.sha256()
        with open(path, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                digest.update(chunk)
        return digest.hexdigest()

    @staticmethod
    def _safe_extract(archive: Path, dest: Path) -> None:
        with tarfile.open(archive, "r:gz") as tar:
            dest_resolved = dest.resolve()
            for member in tar.getmembers():
                target = (dest / member.name).resolve()
                if not str(target).startswith(str(dest_resolved)):
                    raise ValueError(f"Unsafe path in artifact archive: {member.name}")
            tar.extractall(dest)

    # ------------------------------------------------------------------
    # Loading
    # ------------------------------------------------------------------

    def _artifact(self, name: str) -> Path:
        return self.artifacts_dir / name

    def _load_artifacts(self):
        cfg = self.config["artifacts"]

        def resolve(path_value: str) -> Path:
            artifact_path = Path(path_value)
            if artifact_path.is_absolute():
                return artifact_path
            # config paths are relative to the project root
            return (self.config_path.parent.parent / artifact_path).resolve()

        def release_memory() -> None:
            """Return transient decode buffers to the OS between stages —
            keeps peak RSS low on 512MB instances."""
            gc.collect()
            pa.default_memory_pool().release_unused()

        print("Loading recommender artifacts...")

        # --- 1. Interactions (biggest table — loaded first, alone) ---
        # Dictionary-encoded read materialises categories directly instead
        # of expanding 3.6M Python strings (~400MB spike avoided).
        table = pq.read_table(
            resolve(cfg["interactions"]),
            columns=["user_id", "artist_name", "plays"],
            read_dictionary=["user_id", "artist_name"],
        )
        self.interactions = table.to_pandas()
        self.interactions["plays"] = self.interactions["plays"].astype("int32")
        del table
        release_memory()

        # --- 2. Artist tables (only the columns the engines actually use) ---
        from src.recommenders.content_based import AUDIO_FEATURES

        content_df = pd.read_parquet(
            resolve(cfg["content_features"]),
            columns=["artist_name", *AUDIO_FEATURES, "has_content_features"],
            dtype_backend="pyarrow",
        )
        release_memory()

        self.popularity_df = pd.read_parquet(
            resolve(cfg["artist_popularity"]),
            columns=["artist_name", "popularity_score", "unique_listeners"],
            dtype_backend="pyarrow",
        )
        release_memory()

        # --- 3. SVD (meta pickle + memory-mapped float32 factors) ---
        self.svd_rec = SVDRecommender.load_state(resolve(cfg["svd_meta"]))
        self.svd_rec.interactions_df = self.interactions
        release_memory()

        # --- 4. Content-based (rebuilt from parquet — no giant pickle) ---
        self.cb_rec = ContentBasedRecommender().fit(content_df, self.interactions)

        # --- 5. Popularity ---
        self.pop_rec = PopularityRecommender().fit(
            self.popularity_df, self.interactions
        )

        # --- 6. Hybrid (weights from config, engines wired in memory) ---
        hybrid_cfg = self.config["models"]["hybrid"]
        self.hybrid_rec = HybridRecommender(
            w_popularity=hybrid_cfg["w_popularity"],
            w_svd=hybrid_cfg["w_svd"],
            w_content=hybrid_cfg["w_content"],
        ).fit(self.pop_rec, self.svd_rec, self.cb_rec)

        # --- 7. Re-ranking layer (novelty + diversity + dedup) ---
        self.ranker = RecommendationRanker().fit(self.popularity_df, content_df)
        # content table only needed to build the ranker lookups — release it
        del content_df
        release_memory()

        self.total_artists = len(self.popularity_df)
        self.total_users = int(self.interactions["user_id"].nunique())

        print(f"Loaded. Artists: {self.total_artists:,} | Users: {self.total_users:,}")

    # ------------------------------------------------------------------
    # Inference
    # ------------------------------------------------------------------

    def get_similar_artists(self, artist_name: str, k: int = 10):
        # Try SVD first (latent space similarity)
        result = self.svd_rec.similar_artists(artist_name, k=k)
        if not result.empty:
            return result.rename(columns={"similarity": "score"}), "svd"

        # Fall back to content-based
        result = self.cb_rec.similar_artists(artist_name, k=k)
        if not result.empty:
            return result.rename(columns={"similarity_score": "score"}), "content_based"

        return pd.DataFrame(columns=["artist_name", "score"]), "none"

    def get_recommendations(self, user_id: str, k: int = 10, mode: str = "hybrid"):
        if mode == "hybrid":
            candidates = self.hybrid_rec.recommend(
                user_id=user_id, k=50, candidate_pool=100
            )
            ranked = self.ranker.rank(candidates, k=k)
            results = ranked[["artist_name", "ranked_score"]].copy()
            results.columns = ["artist_name", "score"]
            return results, "hybrid"

        elif mode == "svd":
            results = self.svd_rec.recommend(user_id=user_id, k=k, filter_seen=True)
            results = results[["artist_name", "svd_score"]].copy()
            results.columns = ["artist_name", "score"]
            return results, "svd"

        elif mode == "content":
            results = self.cb_rec.recommend_for_user(user_id=user_id, k=k, filter_seen=True)
            results = results[["artist_name", "similarity_score"]].copy()
            results.columns = ["artist_name", "score"]
            return results, "content_based"

        elif mode == "popularity":
            results = self.pop_rec.recommend(user_id=user_id, k=k, filter_seen=True)
            results = results[["artist_name", "popularity_score"]].copy()
            results.columns = ["artist_name", "score"]
            return results, "popularity"

        return pd.DataFrame(columns=["artist_name", "score"]), "none"

    def get_cold_start(self, k: int = 10):
        results = self.pop_rec.recommend_cold_start(k=k)
        results = results[["artist_name", "popularity_score"]].copy()
        results.columns = ["artist_name", "score"]
        return results, "popularity_cold_start"
