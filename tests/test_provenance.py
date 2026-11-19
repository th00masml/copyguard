"""benchmarks/provenance.py reads the model revision from the local HF cache, offline."""

import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "benchmarks"))

from provenance import collect, model_revision, package_versions  # noqa: E402


def test_revision_comes_from_the_snapshot_main_points_at(tmp_path):
    pytest.importorskip("huggingface_hub")
    sha = "0123456789abcdef0123456789abcdef01234567"
    repo = tmp_path / "models--org--model"
    (repo / "refs").mkdir(parents=True)
    (repo / "refs" / "main").write_text(sha)
    (repo / "snapshots" / sha).mkdir(parents=True)
    (repo / "snapshots" / sha / "config.json").write_text("{}")
    assert model_revision("org/model", cache_dir=str(tmp_path)) == sha


def test_missing_model_and_local_path_give_none(tmp_path):
    assert model_revision("org/never-downloaded", cache_dir=str(tmp_path)) is None
    assert model_revision(str(tmp_path)) is None


def test_collect_shape():
    prov = collect([])
    assert set(prov) == {"python", "platform", "packages", "models"}
    assert "mlx-lm" in package_versions()
