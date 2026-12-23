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


# --- Step 3.3: conversion quality tuning -----------------------------------


def get_min_note_duration_s() -> float:
    """Converter ghost-note duration threshold in seconds (env MIN_NOTE_DURATION_S, default 0.09)."""
    try:
        return max(0.0, float(os.getenv("MIN_NOTE_DURATION_S", "0.09")))
    except ValueError:
        return 0.09


def get_min_note_velocity() -> int:
    """Converter ghost-note velocity threshold 0-127 (env MIN_NOTE_VELOCITY, default 20)."""
    try:
        return max(0, min(127, int(float(os.getenv("MIN_NOTE_VELOCITY", "20")))))
    except ValueError:
        return 20


def get_same_pitch_merge_gap_ms() -> float:
    """Same-pitch fragment merge gap in ms (env SAME_PITCH_MERGE_GAP_MS, default 60)."""
    try:
        return max(0.0, float(os.getenv("SAME_PITCH_MERGE_GAP_MS", "60")))
    except ValueError:
        return 60.0


def get_max_chord_voices() -> int:
    """Maximum simultaneous chord voices per beat (env MAX_CHORD_VOICES, default 6)."""
    try:
        return max(1, min(6, int(float(os.getenv("MAX_CHORD_VOICES", "6")))))
    except ValueError:
        return 6


def get_max_chord_fret_span() -> int:
    """Maximum fret span within one chord, open strings excluded (env MAX_CHORD_FRET_SPAN, default 5)."""
    try:
        return max(0, min(22, int(float(os.getenv("MAX_CHORD_FRET_SPAN", "5")))))
    except ValueError:
        return 5


def get_bpm_preferred_min() -> int:
    """Preferred minimum estimated BPM before half-time folding (env BPM_PREFERRED_MIN, default 55).

    55 keeps slow songs (e.g. 63 BPM) from being doubled into 125-126 BPM
    by the half-time folding step; only truly extreme estimates are folded.
    """
    try:
        return max(20, int(float(os.getenv("BPM_PREFERRED_MIN", "55"))))
    except ValueError:
        return 55


def get_bpm_preferred_max() -> int:
    """Preferred maximum estimated BPM before double-time folding (env BPM_PREFERRED_MAX, default 160)."""
    try:
        return max(40, int(float(os.getenv("BPM_PREFERRED_MAX", "160"))))
    except ValueError:
        return 160


# --- Step 3.4: harmonic overtone suppression --------------------------------


def get_overtone_filter_enabled() -> bool:
    """Whether weak +12/+19 semitone overtones are dropped (env OVERTONE_FILTER_ENABLED, default true)."""
    raw = os.getenv("OVERTONE_FILTER_ENABLED", "true").strip().lower()
    return raw not in ("0", "false", "no", "off")


def get_overtone_onset_window_ms() -> float:
    """Overtone onset window in ms (env OVERTONE_ONSET_WINDOW_MS, default 50)."""
    try:
        return max(0.0, float(os.getenv("OVERTONE_ONSET_WINDOW_MS", "50")))
    except ValueError:
        return 50.0


def get_overtone_velocity_ratio() -> float:
    """Overtone velocity ratio 0-1.5 (env OVERTONE_VELOCITY_RATIO, default 0.85).

    A higher note at exactly +12 or +19 semitones is dropped only when its
    velocity is at or below ``ratio`` times the lower note's velocity. The
    clamp allows tuning up to 1.5 (also drop nearly-equal-velocity ghosts).
    """
    try:
        return max(0.0, min(1.5, float(os.getenv("OVERTONE_VELOCITY_RATIO", "0.85"))))
    except ValueError:
        return 0.85


def get_overtone_sustain_velocity_ratio() -> float:
    """Delayed-sustain overtone velocity ratio 0-1.5 (env OVERTONE_SUSTAIN_VELOCITY_RATIO, default 1.0).

    A higher note at exactly +12/+19/+24 semitones that starts *while the
    fundamental is still sounding* (past the onset window, strictly inside
    its span) is dropped when its velocity is at or below ``ratio`` times
    the fundamental's velocity. If real octave melody notes over long bass
    sustains get clipped, lower this (e.g. 0.7-0.85).
    """
    try:
        return max(0.0, min(1.5, float(os.getenv("OVERTONE_SUSTAIN_VELOCITY_RATIO", "1.0"))))
    except ValueError:
        return 1.0


# --- Step 3.4b: lead melody extraction ----------------------------------------


def get_lead_cluster_window_ms() -> float:
    """Lead-melody onset clustering window in ms (env LEAD_CLUSTER_WINDOW_MS, default 50).

    Notes whose onsets fall within this window are treated as one strummed
    chord / rolled arpeggio smear during lead extraction. The 50 ms default
    is tight enough that fast ornaments (hammer-ons, slides, pull-offs)
    survive as separate notes while rolled arpeggio smears still collapse
    onto their melody note.
    """
    try:
        return max(0.0, float(os.getenv("LEAD_CLUSTER_WINDOW_MS", "50")))
    except ValueError:
        return 50.0


def get_drop_high_out_of_range_notes() -> bool:
    """Drop (not octave-fold) notes above the guitar range in the audio path (env DROP_HIGH_OUT_OF_RANGE_NOTES, default true).

    On transcribed guitar audio, pitches above MIDI 86 (fret 22) are almost
    always +12/+19/+24 overtone artifacts; octave-folding them down would
    inject wrong pitches, so the audio-transcription path drops them with a
    warning instead. Direct MIDI uploads keep octave folding.
    """
    raw = os.getenv("DROP_HIGH_OUT_OF_RANGE_NOTES", "true").strip().lower()
    return raw not in ("0", "false", "no", "off")


def get_arrangement_mode() -> str:
    """Live ARRANGEMENT_MODE env value for the audio path (default "playable").

    ``"playable"`` (default) enables the v3.2 harmony- and
    playability-aware guitar arrangement; ``"faithful"`` keeps the
    historical converter behavior. The raw value is echoed honestly (a
    typo is reported by ``GET /api/transcribe-options`` and fails loudly
    with 422 at the use site, matching the TRANSCRIPTION_BACKEND /
    TRANSCRIPTION_PRESET convention) instead of being silently coerced.
    Only the audio path resolves this default: direct ``.mid``/``.midi``
    uploads and the piano-roll re-entry endpoint stay "faithful" unless
    the request opts in, so clean-MIDI round-trips remain deterministic.
    """
    return os.getenv("ARRANGEMENT_MODE", "playable").strip().lower()


# Hard bounds for the audio-path guitar fret ceiling (the same bounds the
# frontend's "Max fret" input is clamped to and ``POST /api/transcribe``
# validates per-request overrides against).
GUITAR_FRET_MIN = 0
GUITAR_FRET_MAX = 22


def get_max_guitar_fret_audio() -> int:
    """Maximum normal fret kept on the audio transcription path (env MAX_GUITAR_FRET_AUDIO, default 22).

    The high E string open is MIDI 64, so ``64 + max_fret`` is the audio
    path's upper pitch ceiling (fret 12 -> MIDI 76, fret 22 -> MIDI 86).
    The default 22 keeps high-position solos intact; lower it (e.g. 12 or
    15) to drop high-fret ghost/overtone artifacts with a warning count.
    Direct ``.mid``/``.midi`` uploads are unaffected and always keep the
    full 0-22 fret range with octave folding.
    """
    try:
        return max(
            GUITAR_FRET_MIN,
            min(GUITAR_FRET_MAX, int(float(os.getenv("MAX_GUITAR_FRET_AUDIO", "22")))),
        )
    except ValueError:
        return 22


def get_save_debug_midi_dir() -> str | None:
    """Optional directory for raw basic-pitch MIDI debug exports (env SAVE_DEBUG_MIDI_DIR, default disabled).

    When set, the audio transcription path saves basic-pitch's raw,
    unfiltered ``PrettyMIDI`` to ``<dir>/<sanitized title stem>_raw.mid``
    before any cleanup/filtering runs, so missed notes can be traced to
    basic-pitch itself rather than the converter's heuristic rules.
    Whitespace-only values are treated as unset.
    """
    raw = (os.getenv("SAVE_DEBUG_MIDI_DIR") or "").strip()
    return raw or None


# --- Step 3.5: direct MIDI upload limit --------------------------------------


def get_max_midi_upload_bytes() -> int:
    """Maximum accepted .mid/.midi upload size in bytes (env MAX_MIDI_UPLOAD_MB, default 10)."""
    try:
        mb = float(os.getenv("MAX_MIDI_UPLOAD_MB", "10"))
    except ValueError:
        mb = 10.0
    return int(max(1.0, mb) * 1024 * 1024)


# --- Step 3.6: audio beat-synchronous quantization ----------------------------


def get_use_audio_beat_tracking() -> bool:
    """Whether the audio path extracts real beat times from the WAV (env USE_AUDIO_BEAT_TRACKING, default true).

    When enabled, ``transcribe_wav`` runs librosa ``onset_strength`` +
    ``beat_track`` on the audio and the converter quantizes on that dynamic
    beat-synchronous grid (reconciled with the manual/estimated BPM at
    ~0.5x/1x/2x, or folded when no manual BPM exists). When disabled, or
    when extraction finds no usable grid, quantization uses the fixed
    tempo grid exactly as before. Direct ``.mid``/``.midi`` uploads are
    never affected.
    """
    raw = os.getenv("USE_AUDIO_BEAT_TRACKING", "true").strip().lower()
    return raw not in ("0", "false", "no", "off")


# --- v2 Step 2: pluggable transcription backends ------------------------------


def get_default_transcription_backend() -> str:
    """Default transcription backend id (env TRANSCRIPTION_BACKEND, default "basic_pitch").

    A server environment naming an unknown backend fails loudly with a
    422 (invalid_transcription_backend) on every transcription request
    instead of silently falling back.
    """
    raw = (os.getenv("TRANSCRIPTION_BACKEND") or "").strip()
    return raw or "basic_pitch"


def get_default_transcription_preset() -> str:
    """Default transcription sensitivity preset id (env TRANSCRIPTION_PRESET, default "balanced").

    "balanced" resolves every basic-pitch knob to ``None`` (the
    ``BASIC_PITCH_*`` env defaults), so the default request behavior is
    identical to a request that sends no preset at all.
    """
    raw = (os.getenv("TRANSCRIPTION_PRESET") or "").strip()
    return raw or "balanced"
