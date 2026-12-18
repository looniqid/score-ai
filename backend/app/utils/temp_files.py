"""Isolated temporary workspaces with guaranteed cleanup (Step 3.1).

Every ``/api/transcribe`` request runs its whole pipeline (upload bytes,
yt-dlp downloads, ffmpeg conversions, transcription artifacts) inside a
private directory managed here. The directory is removed on both the
success and the failure path; a ``weakref.finalize`` safety net also
removes it if the context-manager protocol is ever bypassed.
"""

from __future__ import annotations

import logging
import shutil
import tempfile
import weakref
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator, Optional

logger = logging.getLogger(__name__)

_WORKSPACE_PREFIX = "score_ai_"


def _rmtree_quietly(path: str) -> None:
    """Best-effort removal used by the weakref finalizer safety net."""
    shutil.rmtree(path, ignore_errors=True)


class TempWorkspace:
    """A per-request scratch directory that is always cleaned up."""

    def __init__(self, prefix: str = _WORKSPACE_PREFIX, base_dir: Optional[str] = None) -> None:
        self._prefix = prefix
        self._base_dir = base_dir
        self._path: Optional[Path] = None
        self._finalizer: Optional[weakref.finalize] = None

    @property
    def path(self) -> Path:
        """The workspace root directory (only valid while open)."""
        if self._path is None:
            raise RuntimeError("TempWorkspace is not open (use it as a context manager).")
        return self._path

    def resolve(self, name: str) -> Path:
        """Resolve a file name inside the workspace."""
        return self.path / name

    def __enter__(self) -> "TempWorkspace":
        if self._path is not None:
            raise RuntimeError("TempWorkspace is not reentrant.")
        self._path = Path(tempfile.mkdtemp(prefix=self._prefix, dir=self._base_dir))
        self._finalizer = weakref.finalize(self, _rmtree_quietly, str(self._path))
        return self

    def __exit__(self, exc_type, exc, tb) -> bool:
        try:
            self.cleanup()
        except Exception:
            if exc_type is None:
                raise
            # Never mask the original pipeline failure with a cleanup error.
            logger.exception("Failed to clean up temp workspace %s", self._path)
        return False

    def cleanup(self) -> None:
        """Remove the workspace directory. Idempotent; safe to call twice."""
        if self._finalizer is not None:
            self._finalizer.detach()
            self._finalizer = None
        if self._path is None:
            return
        path, self._path = self._path, None
        shutil.rmtree(path)


@contextmanager
def temp_workspace(
    prefix: str = _WORKSPACE_PREFIX, base_dir: Optional[str] = None
) -> Iterator[Path]:
    """Yield a fresh temporary directory, removed on exit (success or failure)."""
    workspace = TempWorkspace(prefix=prefix, base_dir=base_dir)
    with workspace:
        yield workspace.path