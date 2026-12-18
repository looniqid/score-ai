"""Application configuration loaded from environment variables."""

import os
from dotenv import load_dotenv

load_dotenv()

DEFAULT_CORS_ORIGINS = [
    "http://localhost:5173",
    "http://127.0.0.1:5173",
]


def get_cors_origins() -> list[str]:
    """Return allowed CORS origins from CORS_ORIGINS env var or defaults."""
    raw = os.getenv("CORS_ORIGINS", "")
    if not raw.strip():
        return DEFAULT_CORS_ORIGINS
    return [origin.strip() for origin in raw.split(",") if origin.strip()]


# --- Step 3.1: audio pipeline limits & transcription settings ------------


def get_max_upload_bytes() -> int:
    """Maximum accepted upload size in bytes (env MAX_UPLOAD_MB, default 50)."""
    try:
        mb = float(os.getenv("MAX_UPLOAD_MB", "50"))
    except ValueError:
        mb = 50.0
    return int(max(1.0, mb) * 1024 * 1024)


def get_max_audio_duration_s() -> float:
    """Maximum accepted audio duration in seconds (env MAX_AUDIO_DURATION_S, default 300)."""
    try:
        return max(1.0, float(os.getenv("MAX_AUDIO_DURATION_S", "300")))
    except ValueError:
        return 300.0


def get_temp_dir() -> str | None:
    """Optional override for the temp workspace root (env TEMP_DIR)."""
    return os.getenv("TEMP_DIR") or None


def get_basic_pitch_onset_threshold() -> float:
    """basic-pitch onset threshold (env BASIC_PITCH_ONSET_THRESHOLD, default 0.5)."""
    try:
        return float(os.getenv("BASIC_PITCH_ONSET_THRESHOLD", "0.5"))
    except ValueError:
        return 0.5


def get_basic_pitch_frame_threshold() -> float:
    """basic-pitch frame threshold (env BASIC_PITCH_FRAME_THRESHOLD, default 0.3)."""
    try:
        return float(os.getenv("BASIC_PITCH_FRAME_THRESHOLD", "0.3"))
    except ValueError:
        return 0.3


def get_basic_pitch_min_note_length_ms() -> float:
    """basic-pitch minimum note length in ms (env BASIC_PITCH_MIN_NOTE_LENGTH_MS, default 127.7)."""
    try:
        return float(os.getenv("BASIC_PITCH_MIN_NOTE_LENGTH_MS", "127.7"))
    except ValueError:
        return 127.7
