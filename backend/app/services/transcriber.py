"""ONNX audio transcription for Score-AI (Step 3.1).

Runs the basic-pitch ICASSP 2022 model on the ONNX runtime
(``nmp.onnx``, shipped inside the basic-pitch wheel) -- TensorFlow is
never imported -- and pipes the resulting ``pretty_midi.PrettyMIDI``
straight into the Step 2 converter, whose output is gated by the
deterministic ``alphatex_validator`` before it is ever returned.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Optional

from app.config import (
    get_basic_pitch_frame_threshold,
    get_basic_pitch_min_note_length_ms,
    get_basic_pitch_onset_threshold,
)
from app.services.alphatex_validator import validate_alphatex
from app.services.midi_to_alphatex import ConversionResult, convert_midi_to_alphatex


class TranscriptionError(Exception):
    """Unexpected transcription/conversion failure.

    Raised only for internal failures; this module never returns
    alphaTex that has not passed the deterministic validator.
    """


_MODEL = None


def _get_model():
    """Load and cache the ONNX basic-pitch model (single CPU session)."""
    global _MODEL
    if _MODEL is None:
        from basic_pitch import ICASSP_2022_MODEL_PATH
        from basic_pitch.inference import Model

        _MODEL = Model(ICASSP_2022_MODEL_PATH)
    return _MODEL


def reset_model_cache() -> None:
    """Test hook: drop the cached ONNX model."""
    global _MODEL
    _MODEL = None


_TITLE_CONTROL_CHARS_RE = re.compile(r"[\x00-\x1f\x7f]")
_TITLE_MAX_LEN = 100


def sanitize_title(title: str) -> str:
    """Sanitize a user-derived title for safe embedding in alphaTex headers.

    Strips control/newline characters, backslashes, and quotes (the
    converter's ``\\\\title`` escaping stays as a second layer), collapses
    whitespace, truncates overly long values, and falls back to
    ``"Untitled"`` for empty results.
    """
    cleaned = _TITLE_CONTROL_CHARS_RE.sub(" ", title or "")
    cleaned = cleaned.replace("\\", " ").replace('"', "'")
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned[:_TITLE_MAX_LEN] or "Untitled"


def transcribe_wav(
    wav_path: Path | str,
    *,
    bpm: Optional[int] = None,
    time_signature: str = "4/4",
    instrument: str = "guitar",
    quantize: str = "16th",
    title: str = "Untitled",
    min_note_duration_s: float = 0.06,
    use_tuttut: bool = True,
) -> ConversionResult:
    """Transcribe a mono 22050 Hz WAV into validated alphaTex.

    Args:
        wav_path: Path to the normalized WAV file.
        bpm: Target tempo; ``None`` = estimate from the MIDI tempo map.
        time_signature: Target time signature like ``"4/4"``.
        instrument: ``"guitar"`` or ``"piano"``.
        quantize: ``"8th"`` or ``"16th"`` quantization grid.
        title: Score title used for the ``\\title`` header.
        min_note_duration_s: Ghost-note filter threshold in seconds.
        use_tuttut: Try tuttut's Viterbi fingering optimization for guitar.

    Returns:
        A ``ConversionResult`` whose alphaTex passed the validator.

    Raises:
        ValueError: For invalid caller-supplied parameters (mapped to 422).
        TranscriptionError: For internal transcription/conversion failures.
    """
    title = sanitize_title(title)
    try:
        from basic_pitch.inference import predict
    except Exception as exc:  # pragma: no cover - basic-pitch is a hard requirement
        raise TranscriptionError(f"basic-pitch is not importable: {exc}") from exc

    try:
        model = _get_model()
        _model_output, midi_data, _note_events = predict(
            audio_path=str(wav_path),
            model_or_model_path=model,
            onset_threshold=get_basic_pitch_onset_threshold(),
            frame_threshold=get_basic_pitch_frame_threshold(),
            minimum_note_length=get_basic_pitch_min_note_length_ms(),
        )
    except Exception as exc:
        raise TranscriptionError(f"ONNX transcription failed: {exc}") from exc

    try:
        result = convert_midi_to_alphatex(
            midi_data,
            bpm=bpm,
            time_signature=time_signature,
            instrument=instrument,
            quantize=quantize,
            title=title,
            min_note_duration_s=min_note_duration_s,
            use_tuttut=use_tuttut,
        )
    except ValueError:
        # Invalid caller-supplied parameters (bpm, time signature, ...).
        raise
    except Exception as exc:
        raise TranscriptionError(f"MIDI-to-alphaTex conversion failed: {exc}") from exc

    validation = validate_alphatex(result.alphatex)
    if not validation.valid:
        raise TranscriptionError(
            "Transcription produced alphaTex that failed validation: "
            + "; ".join(validation.errors)
        )
    return result