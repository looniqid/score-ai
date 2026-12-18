"""Audio fetching and normalization for Score-AI (Step 3.1).

Two ingestion paths feed the same normalization step:

* direct uploads (``save_upload``): raw bytes + original filename,
* URLs (``download_audio``): fetched with the ``yt-dlp`` Python API
  (Bilibili and other supported sites).

Both are converted to a mono 22050 Hz 16-bit PCM WAV via the system
``ffmpeg`` binary, which keeps the basic-pitch input small and fast and
matches the pipeline described in ARCHITECTURE_AND_WORKFLOW.md.
"""

from __future__ import annotations

import shutil
import subprocess
import wave
from pathlib import Path
from typing import Optional
from urllib.parse import urlparse

ALLOWED_AUDIO_EXTENSIONS = frozenset({".wav", ".mp3", ".m4a", ".flac", ".ogg", ".aac"})
ALLOWED_MIDI_EXTENSIONS = frozenset({".mid", ".midi"})
TARGET_SAMPLE_RATE = 22050
FFMPEG_TIMEOUT_S = 600
_YT_DLP_SOCKET_TIMEOUT_S = 30
_MAX_DOWNLOAD_FILESIZE_BYTES = 200 * 1024 * 1024


class AudioFetchError(Exception):
    """Base class for audio ingestion failures."""


class FFmpegUnavailableError(AudioFetchError):
    """The system ffmpeg binary was not found on PATH."""


class UnsupportedAudioFormatError(AudioFetchError):
    """The uploaded file has an unsupported extension."""


class AudioTooLongError(AudioFetchError):
    """The audio exceeds the configured maximum duration."""


class InvalidMidiError(AudioFetchError):
    """The uploaded .mid/.midi file is corrupted or cannot be parsed."""


def save_upload(data: bytes, filename: str, workspace: Path) -> Path:
    """Validate the extension of an uploaded file and persist it in the workspace.

    Accepts the audio formats in ``ALLOWED_AUDIO_EXTENSIONS`` plus direct
    ``.mid`` / ``.midi`` files (which skip ffmpeg + basic-pitch entirely and
    are converted straight to alphaTex).
    """
    extension = Path(filename or "").suffix.lower()
    if extension not in ALLOWED_AUDIO_EXTENSIONS | ALLOWED_MIDI_EXTENSIONS:
        allowed = ", ".join(sorted(ALLOWED_AUDIO_EXTENSIONS | ALLOWED_MIDI_EXTENSIONS))
        shown = extension or "(no extension)"
        raise UnsupportedAudioFormatError(
            f"Unsupported file format {shown!r}. Allowed formats: {allowed}."
        )
    destination = workspace / f"input{extension}"
    destination.write_bytes(data)
    return destination


def is_midi_filename(filename: str) -> bool:
    """Return True when ``filename`` has a .mid/.midi extension."""
    return Path(filename or "").suffix.lower() in ALLOWED_MIDI_EXTENSIONS


def _validate_url(url: str) -> None:
    """Reject anything that is not a plain http(s) URL."""
    parsed = urlparse(url or "")
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        raise AudioFetchError(f"Only http(s) URLs are supported, got {url!r}.")


def download_audio(
    url: str,
    workspace: Path,
    max_duration_s: Optional[float] = None,
) -> Path:
    """Download the best available audio stream for ``url`` into the workspace.

    Metadata is probed (without downloading) first so live streams and
    obviously over-long tracks are rejected before any bytes are fetched;
    the download itself is capped in size and socket timeout. The actual
    downloaded file path is returned (its extension is whatever yt-dlp
    chose, e.g. ``.webm`` or ``.m4a``).
    """
    _validate_url(url)
    import yt_dlp

    output_template = str(workspace / "yt_audio.%(ext)s")
    base_options: dict = {
        "format": "bestaudio/best",
        "outtmpl": output_template,
        "quiet": True,
        "no_warnings": True,
        "noprogress": True,
        "restrictfilenames": True,
        "noplaylist": True,
        "socket_timeout": _YT_DLP_SOCKET_TIMEOUT_S,
        "max_filesize": _MAX_DOWNLOAD_FILESIZE_BYTES,
    }

    # Pre-flight metadata probe (no bytes downloaded).
    probe_options = {**base_options, "skip_download": True}
    try:
        with yt_dlp.YoutubeDL(probe_options) as probe:
            info = probe.extract_info(url, download=False)
    except Exception as exc:
        raise AudioFetchError(f"Could not inspect the provided URL: {exc}") from exc

    if info:
        if info.get("_type") == "playlist" or info.get("entries"):
            raise AudioFetchError(
                "Playlists are not supported; provide a single video URL."
            )
        if info.get("is_live"):
            raise AudioFetchError(
                "Live streams are not supported; provide a recorded video URL."
            )
        duration = info.get("duration")
        if (
            isinstance(duration, (int, float))
            and max_duration_s is not None
            and duration > max_duration_s
        ):
            raise AudioTooLongError(
                f"The video is {int(duration)}s long, exceeding the "
                f"{max_duration_s:.0f}s limit."
            )

    try:
        with yt_dlp.YoutubeDL(base_options) as ydl:
            ydl.download([url])
    except Exception as exc:
        raise AudioFetchError(
            f"Could not download audio from the provided URL: {exc}"
        ) from exc

    downloads = [p for p in workspace.iterdir() if p.name.startswith("yt_audio.")]
    if not downloads:
        raise AudioFetchError("The download finished but produced no audio file.")
    # Return the actual downloaded file (most recently written) instead of
    # assuming a fixed extension.
    return max(downloads, key=lambda p: p.stat().st_mtime)


def _ffmpeg_binary() -> str:
    binary = shutil.which("ffmpeg")
    if binary is None:
        raise FFmpegUnavailableError(
            "ffmpeg is required to process audio but was not found on PATH. "
            "Install ffmpeg (e.g. 'winget install Gyan.FFmpeg') and restart the server."
        )
    return binary


def normalize_to_wav(
    input_path: Path,
    workspace: Path,
    timeout_s: int = FFMPEG_TIMEOUT_S,
    max_duration_s: Optional[float] = None,
) -> Path:
    """Convert any audio file to mono 22050 Hz 16-bit PCM WAV via ffmpeg.

    When ``max_duration_s`` is given the output is truncated at
    ``max_duration_s + 1`` seconds, so a compressed multi-hour file can
    never produce a huge WAV before :func:`enforce_duration_limit`
    rejects it.
    """
    ffmpeg = _ffmpeg_binary()
    output_path = workspace / "audio.wav"
    command = [
        ffmpeg,
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        str(input_path),
    ]
    if max_duration_s is not None:
        command += ["-t", str(int(max_duration_s) + 1)]
    command += [
        "-vn",
        "-ac",
        "1",
        "-ar",
        str(TARGET_SAMPLE_RATE),
        "-c:a",
        "pcm_s16le",
        str(output_path),
    ]
    try:
        completed = subprocess.run(
            command,
            capture_output=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout_s,
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        raise AudioFetchError(
            f"ffmpeg timed out after {timeout_s}s while converting the audio."
        ) from exc
    except OSError as exc:
        raise AudioFetchError(f"Could not run ffmpeg: {exc}") from exc

    if completed.returncode != 0 or not output_path.exists():
        stderr_tail = (completed.stderr or "").strip().splitlines()[-5:]
        detail = " | ".join(stderr_tail) if stderr_tail else "no stderr output"
        raise AudioFetchError(f"ffmpeg failed to convert the audio to WAV: {detail}")
    return output_path


def probe_duration_wav(wav_path: Path) -> float:
    """Return the duration of a PCM WAV file in seconds (stdlib ``wave``)."""
    with wave.open(str(wav_path), "rb") as wav:
        return wav.getnframes() / float(wav.getframerate())


def enforce_duration_limit(wav_path: Path, max_duration_s: float) -> float:
    """Raise ``AudioTooLongError`` when the WAV exceeds ``max_duration_s``."""
    duration = probe_duration_wav(wav_path)
    if duration > max_duration_s:
        raise AudioTooLongError(
            f"The audio is {duration:.0f}s long, exceeding the "
            f"{max_duration_s:.0f}s limit."
        )
    return duration