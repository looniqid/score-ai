"""Unit tests for app.utils.temp_files (Step 3.1)."""

import shutil
from pathlib import Path

import pytest

from app.utils.temp_files import TempWorkspace, temp_workspace


def test_workspace_creates_unique_directories() -> None:
    with temp_workspace() as path_a, temp_workspace() as path_b:
        assert path_a.is_dir()
        assert path_b.is_dir()
        assert path_a != path_b


def test_workspace_removed_on_success(tmp_path: Path) -> None:
    with temp_workspace(base_dir=str(tmp_path)) as path:
        (path / "audio.wav").write_bytes(b"data")
    assert not path.exists()


def test_workspace_removed_on_failure(tmp_path: Path) -> None:
    with pytest.raises(RuntimeError, match="boom"):
        with temp_workspace(base_dir=str(tmp_path)) as path:
            (path / "input.mp3").write_bytes(b"data")
            raise RuntimeError("boom")
    assert not path.exists()


def test_cleanup_is_idempotent(tmp_path: Path) -> None:
    workspace = TempWorkspace(base_dir=str(tmp_path))
    with workspace:
        target = workspace.path
        workspace.resolve("marker.txt").write_text("x")
    assert not target.exists()
    workspace.cleanup()  # second call must be a no-op
    workspace.cleanup()


def test_resolve_and_path_raise_before_open() -> None:
    workspace = TempWorkspace()
    with pytest.raises(RuntimeError):
        _ = workspace.path
    with pytest.raises(RuntimeError):
        workspace.resolve("x.txt")


def test_cleanup_error_does_not_mask_original_exception(tmp_path: Path, monkeypatch) -> None:
    def _burning_rmtree(*args, **kwargs):
        raise OSError("disk on fire")

    monkeypatch.setattr(shutil, "rmtree", _burning_rmtree)
    with pytest.raises(RuntimeError, match="boom"), TempWorkspace(base_dir=str(tmp_path)):
        raise RuntimeError("boom")
