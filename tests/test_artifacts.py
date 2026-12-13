# tests/test_artifacts.py
"""Artifact bootstrap helpers: safe extraction + clear missing-artifact errors."""

import io
import tarfile

import pytest

from src.api.recommender import RecommenderService


def _make_tar(path, members: dict[str, bytes]):
    with tarfile.open(path, "w:gz") as tar:
        for name, payload in members.items():
            info = tarfile.TarInfo(name=name)
            info.size = len(payload)
            tar.addfile(info, io.BytesIO(payload))


def test_safe_extract_accepts_normal_archive(tmp_path):
    archive = tmp_path / "ok.tar.gz"
    _make_tar(archive, {"svd_recommender.pkl": b"fake", "x.parquet": b"y"})

    dest = tmp_path / "out"
    dest.mkdir()
    RecommenderService._safe_extract(archive, dest)

    assert (dest / "svd_recommender.pkl").read_bytes() == b"fake"
    assert (dest / "x.parquet").read_bytes() == b"y"


def test_safe_extract_blocks_path_traversal(tmp_path):
    archive = tmp_path / "evil.tar.gz"
    with tarfile.open(archive, "w:gz") as tar:
        info = tarfile.TarInfo(name="../evil.txt")
        payload = b"pwned"
        info.size = len(payload)
        tar.addfile(info, io.BytesIO(payload))

    dest = tmp_path / "out"
    dest.mkdir()
    with pytest.raises(ValueError, match="Unsafe path"):
        RecommenderService._safe_extract(archive, dest)


def test_missing_artifacts_error_mentions_recovery_options(tmp_path):
    config = tmp_path / "config.yaml"
    config.write_text(
        "models:\n  hybrid: {w_popularity: 0.1, w_svd: 0.6, w_content: 0.3}\n"
        "artifacts:\n  svd_recommender: nope.pkl\n"
    )
    with pytest.raises(FileNotFoundError) as exc:
        RecommenderService(
            config_path=config,
            artifacts_dir=tmp_path / "empty",
            artifacts_url=None,
        )
    message = str(exc.value)
    assert "train_pipeline" in message
    assert "ARTIFACTS_URL" in message
