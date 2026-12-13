import numpy as np
import pandas as pd

AUDIO_FEATURES = [
    "danceability", "energy", "loudness", "speechiness",
    "acousticness", "instrumentalness", "liveness", "valence", "tempo"
]


def _unit_rows(matrix: np.ndarray) -> np.ndarray:
    """L2-normalize each row, guarding against zero-norm rows."""
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    return matrix / np.maximum(norms, 1e-12)


class ContentBasedRecommender:


    def __init__(self):
        self.feature_matrix = None    # numpy array, shape (n_matched, 9)
        self.feature_unit = None      # L2-normalized rows of feature_matrix
        self.matched_artists = None   # artist names corresponding to matrix rows
        self.similarity_matrix = None # optional precomputed (n_matched x n_matched) cosine sim (analysis only)
        self.interactions_df = None   # listening history (shared reference — do not mutate)
        self.total_artists = 0
        self.is_fitted = False

    def fit(
        self,
        content_df: pd.DataFrame,
        interactions_df: pd.DataFrame,
        precompute_similarity: bool = False
    ):
        """
        Build the artist audio-feature matrix.

        Similarity is computed on demand per query (single-row cosine),
        so the full N×N similarity matrix is NOT stored by default —
        it would waste hundreds of MB of RAM/pickle size for no
        inference benefit. Pass precompute_similarity=True only for
        offline analysis (e.g. plotting the similarity distribution).

        interactions_df is stored as a shared reference (no copy) to
        keep memory flat when several recommenders share one history.
        """
        matched = content_df[content_df["has_content_features"]].copy()
        matched = matched.reset_index(drop=True)

        self.matched_artists = matched["artist_name"].to_numpy()
        self.feature_matrix = matched[AUDIO_FEATURES].to_numpy(dtype=np.float32)
        self.feature_unit = _unit_rows(self.feature_matrix)
        self.total_artists = len(content_df)
        self.interactions_df = interactions_df

        if precompute_similarity:
            print(f"Computing similarity matrix for {len(self.matched_artists):,} artists...")
            self.similarity_matrix = self.feature_unit @ self.feature_unit.T
            print(f"Similarity matrix shape: {self.similarity_matrix.shape}")
            print(f"Memory usage: {self.similarity_matrix.nbytes / 1e6:.1f} MB")
        else:
            self.similarity_matrix = None

        self.is_fitted = True
        return self

    def _get_artist_index(self, artist_name: str):

        matches = np.where(self.matched_artists == artist_name)[0]
        if len(matches) == 0:
            return None
        return matches[0]

    def similar_artists(
        self,
        artist_name: str,
        k: int = 10,
        filter_input: bool = True
    ) -> pd.DataFrame:

        assert self.is_fitted, "Call fit() first"

        idx = self._get_artist_index(artist_name)

        if idx is None:

            print(f"'{artist_name}' has no content features. "
                  f"Covered artists: {len(self.matched_artists):,} / "
                  f"{self.total_artists:,} total.")
            return pd.DataFrame(columns=["artist_name", "similarity_score"])

        # Cosine similarity of this artist against all matched artists.
        # Computed on demand from the cached unit-norm rows — one row vs N
        # is microseconds and avoids storing the full N×N matrix.
        sim_scores = self.feature_unit @ self.feature_unit[idx]


        sorted_indices = np.argsort(sim_scores)[::-1]

        results = []
        for i in sorted_indices:
            if filter_input and i == idx:
                continue
            results.append({
                "artist_name": self.matched_artists[i],
                "similarity_score": round(float(sim_scores[i]), 4)
            })
            if len(results) == k:
                break

        return pd.DataFrame(results)

    def _build_user_profile(self, user_id: str) -> np.ndarray:

        user_interactions = self.interactions_df[
            self.interactions_df["user_id"] == user_id
        ].copy()

        if user_interactions.empty:
            return None


        user_interactions = user_interactions[
            user_interactions["artist_name"].isin(self.matched_artists)
        ]

        if user_interactions.empty:
            return None


        profile_vector = np.zeros(len(AUDIO_FEATURES), dtype=np.float32)
        total_weight = 0.0

        for _, row in user_interactions.iterrows():
            idx = self._get_artist_index(row["artist_name"])
            if idx is None:
                continue
            weight = np.log1p(row["plays"])
            profile_vector += weight * self.feature_matrix[idx]
            total_weight += weight

        if total_weight == 0:
            return None

        return profile_vector / total_weight

    def recommend_for_user(
        self,
        user_id: str,
        k: int = 10,
        filter_seen: bool = True
    ) -> pd.DataFrame:

        assert self.is_fitted, "Call fit() first"

        profile = self._build_user_profile(user_id)

        if profile is None:
            print(f"User '{user_id[:12]}...' has no artists with content features. "
                  f"Cannot generate content-based recommendations.")
            return pd.DataFrame(
                columns=["artist_name", "similarity_score", "recommendation_source"]
            )

        profile_unit = profile / max(float(np.linalg.norm(profile)), 1e-12)
        sim_scores = self.feature_unit @ profile_unit
        heard = set()
        if filter_seen:
            heard = set(
                self.interactions_df.loc[
                    self.interactions_df["user_id"] == user_id, "artist_name"
                ].values
            )

        sorted_indices = np.argsort(sim_scores)[::-1]

        results = []
        for i in sorted_indices:
            artist = self.matched_artists[i]
            if artist in heard:
                continue
            results.append({
                "artist_name": artist,
                "similarity_score": round(float(sim_scores[i]), 4),
                "recommendation_source": "content_based"
            })
            if len(results) == k:
                break

        return pd.DataFrame(results)
