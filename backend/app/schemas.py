"""Pydantic schemas for Step 1 backend endpoints."""

from typing import Optional

from pydantic import BaseModel


class HealthResponse(BaseModel):
    """Response model for GET /api/health."""

    status: str


class MockScoreResponse(BaseModel):
    """Response model for GET /api/mock-score."""

    title: str
    bpm: int
    time_signature: str
    instrument: str
    alphatex: str


class TranscribeResponse(BaseModel):
    """Response model for POST /api/transcribe (REQUIREMENTS.md section 4)."""

    job_id: str
    bpm: int
    time_signature: str
    instrument: str
    alphatex: str
    warnings: list[str]


class TranscribeErrorDetail(BaseModel):
    """Structured error payload returned inside FastAPI's ``detail`` field."""

    code: str
    message: str


# --- v2 Step 1: advanced transcription options (audio path) ------------------


class TranscriptionAdvancedOptions(BaseModel):
    """Optional per-request overrides for the audio transcription path.

    Every field defaults to ``None`` = "use the server/env default", so
    requests that omit them behave exactly as before. The direct
    ``.mid``/``.midi`` upload fast path ignores all overrides (a warning is
    appended when any were supplied).
    """

    use_audio_beat_tracking: Optional[bool] = None
    overtone_filter_enabled: Optional[bool] = None
    drop_high_out_of_range_notes: Optional[bool] = None
    max_guitar_fret_audio: Optional[int] = None
    transcription_backend: Optional[str] = None
    transcription_preset: Optional[str] = None


class TranscribeBackendInfo(BaseModel):
    """One registered transcription backend as exposed by /api/transcribe-options."""

    id: str
    label: str
    description: str
    available: bool
    unavailable_reason: Optional[str] = None


class TranscribePresetInfo(BaseModel):
    """One transcription sensitivity preset as exposed by /api/transcribe-options."""

    id: str
    label: str
    description: str


class TranscribeOptionsResponse(BaseModel):
    """Response model for GET /api/transcribe-options.

    Returns the live server defaults resolved from the config getters (no
    hardcoded drift) plus the hard fret bounds the frontend input and the
    per-request validation share, and the dynamically listed transcription
    backends (with availability) and sensitivity presets.
    """

    use_audio_beat_tracking: bool
    overtone_filter_enabled: bool
    drop_high_out_of_range_notes: bool
    max_guitar_fret_audio: int
    guitar_fret_min: int
    guitar_fret_max: int
    transcription_backend: str
    transcription_preset: str
    transcription_backends: list[TranscribeBackendInfo]
    transcription_presets: list[TranscribePresetInfo]
