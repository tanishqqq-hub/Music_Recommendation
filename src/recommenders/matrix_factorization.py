
from __future__ import annotations

import pickle
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

if TYPE_CHECKING:
    from scipy.sparse import csr_matrix

# scipy / sklearn are training-time dependencies only — imported lazily
# inside fit() so the serving process never pays their ~60MB import cost.


class _ClassEncoder:
    """LabelEncoder-compatible encoder rebuilt from a plain class array.

    Load-time replacement for sklearn.preprocessing.LabelEncoder: the slim
    state format stores only the class list, so we rebuild the str->index
    map ourselves and keep sklearn out of the serving import chain.
    """

    def __init__(self, classes):
        self.classes_ = np.asarray(classes)
        self._index = {c: i for i, c in enumerate(self.classes_)}

    def transform(self, values):
        try:
            return np.array([self._index[v] for v in values], dtype=np.int64)
        except KeyError as exc:
            raise ValueError(f"unseen labels: {exc}") from None

# Slim on-disk format for save_state/load_state:
#   svd_meta.pkl     — small dict (n_factors + encoder classes)
#   user_factors.npy — float32, memory-mapped at load (no RAM spike)
#   artist_factors.npy
# No sklearn objects are pickled (avoids cross-version unpickle warnings).
SVD_STATE_VERSION = 3


class SVDRecommender:
    """
    Matrix Factorization via Truncated SVD for implicit feedback.

    Decomposes the user-artist interaction matrix R into:
        R ≈ U × S × V^T
    where:
        U : (n_users   × n_factors) — user factor matrix
        S : (n_factors,)            — singular values (importance of each factor)
        V : (n_artists × n_factors) — artist factor matrix

    User and artist embeddings are obtained by absorbing singular
    values into both factor matrices:
        user_factors   = U × sqrt(S)
        artist_factors = V × sqrt(S)

    Why absorb sqrt(S) into both sides:
    The raw U and V matrices are orthonormal — their dot products
    don't reflect the importance of each latent dimension. Absorbing
    sqrt(S) scales each factor dimension by its importance, so that
    dot products between user and artist vectors produce meaningful
    relevance scores.

    Why Truncated SVD (not full SVD):
    Full SVD on a 75K × 145K matrix is computationally infeasible.
    Truncated SVD computes only the top-k singular vectors
    (the k most important latent dimensions), which is both
    feasible and sufficient — the remaining dimensions capture
    noise, not signal.
    """

    def __init__(self, n_factors: int = 100):
        self.n_factors = n_factors
        self.user_factors = None      # shape: (n_users, n_factors)
        self.artist_factors = None    # shape: (n_artists, n_factors)
        self.user_enc = None
        self.artist_enc = None
        self.idx_to_artist = None
        self.interactions_df = None
        self.is_fitted = False

    def fit(
        self,
        matrix: csr_matrix,
        user_enc,
        artist_enc,
        interactions_df: pd.DataFrame
    ):
        """
        Decompose the interaction matrix using truncated SVD.
        """
        from scipy.sparse.linalg import svds  # heavy — training only
        from sklearn.preprocessing import normalize  # training only

        self.user_enc = user_enc
        self.artist_enc = artist_enc
        self.idx_to_artist = artist_enc.classes_
        # Shared reference — the service owns the single interactions table
        self.interactions_df = interactions_df

        print(f"Running truncated SVD: {matrix.shape} -> {self.n_factors} factors...")

        # scipy svds returns smallest singular values by default
        # k must be < min(matrix.shape) - 1
        # Returns U (n_users x k), S (k,), Vt (k x n_artists)
        U, S, Vt = svds(matrix.astype(np.float32), k=self.n_factors)

        # svds returns singular values in ascending order — reverse to descending
        U  = U[:, ::-1]
        S  = S[::-1]
        Vt = Vt[::-1, :]

        # Absorb sqrt of singular values into both factor matrices
        sqrt_S = np.sqrt(S)
        self.user_factors   = U  * sqrt_S          # (n_users, n_factors)
        self.artist_factors = Vt.T * sqrt_S        # (n_artists, n_factors)

        # L2-normalize for cosine similarity recommendations
        self.user_factors   = normalize(self.user_factors,   norm="l2")
        self.artist_factors = normalize(self.artist_factors, norm="l2")

        self.is_fitted = True
        print("SVD complete.")
        print(f"User factors:   {self.user_factors.shape}")
        print(f"Artist factors: {self.artist_factors.shape}")
        print(f"Top singular values: {S[:5].round(2)}")
        return self

    def save_state(self, meta_path) -> None:
        """
        Persist a slim inference state next to ``meta_path``.

        Writes three files instead of one big pickle:
          * ``svd_meta.pkl``      — hyperparameters + encoder classes
          * ``user_factors.npy``  — float32 (mmap-loaded, no RAM spike)
          * ``artist_factors.npy``

        The 3.6M-row interactions table is NOT stored — the API loads it
        once and shares the reference across recommenders.
        """
        meta_path = Path(meta_path)
        user_path = meta_path.with_name("user_factors.npy")
        artist_path = meta_path.with_name("artist_factors.npy")

        np.save(user_path, self.user_factors.astype(np.float32))
        np.save(artist_path, self.artist_factors.astype(np.float32))

        meta = {
            "format_version": SVD_STATE_VERSION,
            "n_factors": self.n_factors,
            "user_factors": user_path.name,
            "artist_factors": artist_path.name,
            "user_classes": np.asarray(self.user_enc.classes_),
            "artist_classes": np.asarray(self.artist_enc.classes_),
        }
        with open(meta_path, "wb") as f:
            pickle.dump(meta, f, protocol=pickle.HIGHEST_PROTOCOL)

    @classmethod
    def load_state(cls, meta_path) -> "SVDRecommender":
        """
        Load a state written by save_state().

        Factor matrices are opened with ``mmap_mode="r"`` — pages are
        demand-loaded and remain file-backed (reclaimable under memory
        pressure), which keeps startup RSS low on small instances.
        interactions_df is left None; the caller attaches the shared table.
        """
        meta_path = Path(meta_path)
        with open(meta_path, "rb") as f:
            meta = pickle.load(f)

        if not isinstance(meta, dict) or meta.get("format_version") != SVD_STATE_VERSION:
            raise ValueError(
                f"Unsupported SVD state format in {meta_path} — "
                f"expected format_version={SVD_STATE_VERSION}. "
                "Regenerate artifacts with scripts/train_pipeline.py"
            )

        base_dir = meta_path.parent
        inst = cls(n_factors=meta["n_factors"])
        inst.user_factors = np.load(
            base_dir / meta["user_factors"], mmap_mode="r"
        )
        inst.artist_factors = np.load(
            base_dir / meta["artist_factors"], mmap_mode="r"
        )
        # Rebuild encoders from plain class arrays (no sklearn at serve time)
        inst.user_enc = _ClassEncoder(meta["user_classes"])
        inst.artist_enc = _ClassEncoder(meta["artist_classes"])
        inst.idx_to_artist = inst.artist_enc.classes_
        inst.interactions_df = None
        inst.is_fitted = True
        return inst

    def recommend(
        self,
        user_id: str,
        k: int = 10,
        filter_seen: bool = True
    ) -> pd.DataFrame:
        """
        Recommend artists by finding the nearest artist vectors
        to the user's latent factor vector.

        This is a simple dot product (cosine similarity after L2 norm)
        between the user vector and all artist vectors.
        O(n_artists × n_factors) — much faster than memory-based CF.
        """
        assert self.is_fitted, "Call fit() first"

        if user_id not in self.user_enc.classes_:
            return pd.DataFrame(
                columns=["artist_name", "svd_score", "recommendation_source"]
            )

        user_idx = self.user_enc.transform([user_id])[0]
        user_vec = self.user_factors[user_idx]  # shape: (n_factors,)

        # Dot product with all artist vectors — shape: (n_artists,)
        scores = self.artist_factors.dot(user_vec)

        # Filter seen artists
        heard = set()
        if filter_seen:
            heard = set(
                self.interactions_df.loc[
                    self.interactions_df["user_id"] == user_id, "artist_name"
                ].values
            )

        sorted_indices = np.argsort(scores)[::-1]

        results = []
        for idx in sorted_indices:
            artist_name = self.idx_to_artist[idx]
            if artist_name in heard:
                continue
            results.append({
                "artist_name": artist_name,
                "svd_score": round(float(scores[idx]), 4),
                "recommendation_source": "svd_mf"
            })
            if len(results) == k:
                break

        return pd.DataFrame(results)

    def similar_artists(
        self,
        artist_name: str,
        k: int = 10
    ) -> pd.DataFrame:
        """
        Find artists with similar latent factor vectors.
        Useful for item cold start and 'fans also like' features.
        """
        assert self.is_fitted, "Call fit() first"

        if artist_name not in self.artist_enc.classes_:
            print(f"'{artist_name}' not in artist encoder.")
            return pd.DataFrame(columns=["artist_name", "similarity"])

        artist_idx = self.artist_enc.transform([artist_name])[0]
        artist_vec = self.artist_factors[artist_idx]

        scores = self.artist_factors.dot(artist_vec)
        scores[artist_idx] = -1  # exclude self

        top_indices = np.argsort(scores)[::-1][:k]

        return pd.DataFrame({
            "artist_name": [self.idx_to_artist[i] for i in top_indices],
            "similarity":  [round(float(scores[i]), 4) for i in top_indices]
        })
