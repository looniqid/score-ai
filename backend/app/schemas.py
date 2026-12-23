"""Pydantic schemas for Step 1 backend endpoints."""

from typing import Optional

from pydantic import BaseModel, Field, model_validator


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


class TranscribeNote(BaseModel):
    """One post-filter / pre-quantization note (v3.1 piano-roll cutpoint).

    ``id`` is a stable frontend key: optional on input (empty string means
    "none supplied"), populated server-side (``"n0"``, ``"n1"``, ...) in
    transcription responses.
    """

    id: str = ""
    pitch: int = Field(ge=0, le=127)
    start_s: float = Field(ge=0.0, allow_inf_nan=False)
    end_s: float = Field(ge=0.0, allow_inf_nan=False)
    velocity: int = Field(ge=1, le=127)

    @model_validator(mode="after")
    def _end_after_start(self) -> "TranscribeNote":
        if self.end_s <= self.start_s:
            raise ValueError("end_s must be greater than start_s")
        return self


class TranscribeResponse(BaseModel):
    """Response model for POST /api/transcribe (REQUIREMENTS.md section 4).

    ``notes`` (v3.1) is the extracted post-filter / pre-quantization note
    list feeding the piano-roll editor; ``duration_s`` is the latest note
    end in seconds. Both are additive: existing callers ignore them.
    """

    job_id: str
    bpm: int
    time_signature: str
    instrument: str
    alphatex: str
    warnings: list[str]
    notes: list[TranscribeNote] = []
    duration_s: float = 0.0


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
    # v3.2: "playable" = harmony- & playability-aware guitar arrangement;
    # "faithful" = historical converter behavior. Audio path only.
    arrangement_mode: Optional[str] = None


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
    arrangement_mode: str
    transcription_backend: str
    transcription_preset: str
    transcription_backends: list[TranscribeBackendInfo]
    transcription_presets: list[TranscribePresetInfo]


# --- v3.1 Step 1: piano-roll note re-entry endpoints -------------------------


class NotesToAlphatexRequest(BaseModel):
    """Request body for POST /api/notes-to-alphatex.

    Edited notes (from the piano roll) plus the score parameters of the
    original transcription, so re-generating the tab is deterministic and
    skips basic-pitch/ffmpeg entirely. ``skip_cleanup`` defaults to ``True``
    (the edited notes are the source of truth: no ghost/velocity/merge/
    overtone/lead re-filtering); a caller can opt back into the standard
    denoising by passing ``False``.
    """

    title: str = "Untitled"
    tempo_bpm: Optional[int] = None
    time_signature: str = "4/4"
    instrument: str = "guitar"
    quantize: str = "16th"
    mode: str = "full"
    # v3.2: "faithful" (default) keeps the deterministic re-entry behavior;
    # "playable" opts the edited notes into the harmony- & playability-aware
    # guitar arrangement.
    arrangement: str = "faithful"
    skip_cleanup: bool = True
    notes: list[TranscribeNote]


class NotesToAlphatexResponse(BaseModel):
    """Response body for POST /api/notes-to-alphatex."""

    alphatex: str
    bpm: int
    time_signature: str
    instrument: str
    warnings: list[str]


class NotesToMidiRequest(BaseModel):
    """Request body for POST /api/notes-to-midi (velocity-preserving export).

    Clearly separated from alphaTab's client-side default-velocity ``.mid``
    export: this rebuilds a Standard MIDI File server-side with the exact
    per-note velocities from the edited piano-roll note list.
    """

    title: str = "Untitled"
    tempo_bpm: Optional[int] = None
    instrument: str = "guitar"
    notes: list[TranscribeNote]
