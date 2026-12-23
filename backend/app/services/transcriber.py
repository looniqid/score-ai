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
from typing import Optional, Sequence

import pretty_midi

from app.config import (
    get_arrangement_mode,
    get_bpm_preferred_max,
    get_bpm_preferred_min,
    get_default_transcription_backend,
    get_default_transcription_preset,
    get_drop_high_out_of_range_notes,
    get_lead_cluster_window_ms,
    get_max_chord_fret_span,
    get_max_chord_voices,
    get_max_guitar_fret_audio,
    get_min_note_duration_s,
    get_min_note_velocity,
    get_overtone_filter_enabled,
    get_overtone_onset_window_ms,
    get_overtone_sustain_velocity_ratio,
    get_overtone_velocity_ratio,
    get_save_debug_midi_dir,
    get_same_pitch_merge_gap_ms,
    get_use_audio_beat_tracking,
)
from app.services.alphatex_validator import validate_alphatex
from app.services.midi_to_alphatex import (
    ConversionResult,
    _sanitize_beat_times,
    convert_midi_to_alphatex,
)
from app.services.transcription_backends import (
    get_backend,
    get_preset,
)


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
# Characters that are unsafe in Windows/POSIX filenames (on top of the
# control characters, quotes, and backslashes already removed by
# ``sanitize_title``).
_FILENAME_UNSAFE_RE = re.compile(r'[<>:"/\\|?*\x00-\x1f]')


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


def _debug_midi_filename(title: str) -> str:
    """Filesystem-safe ``<stem>_raw.mid`` name for a debug MIDI export."""
    stem = _FILENAME_UNSAFE_RE.sub("_", title or "").strip().strip("._")
    return (stem or "debug") + "_raw.mid"


def _save_debug_midi(
    midi_data: pretty_midi.PrettyMIDI, title: str
) -> tuple[Path | None, str | None]:
    """Persist the raw, unfiltered basic-pitch MIDI for offline inspection.

    Returns ``(path, None)`` on success, ``(None, reason)`` on failure, and
    ``(None, None)`` when ``SAVE_DEBUG_MIDI_DIR`` is unset. The caller must
    invoke this *before* any converter cleanup runs, so the file reflects
    exactly what basic-pitch detected. Never raises: the debug export is
    diagnostic only and must not fail a transcription.
    """
    debug_dir = get_save_debug_midi_dir()
    if debug_dir is None:
        return None, None
    try:
        target_dir = Path(debug_dir)
        target_dir.mkdir(parents=True, exist_ok=True)
        path = target_dir / _debug_midi_filename(title)
        midi_data.write(str(path))
        return path, None
    except Exception as exc:
        return None, (
            f"SAVE_DEBUG_MIDI_DIR is set but the raw MIDI debug export "
            f"failed: {exc}"
        )


# --- Step 3.6: audio beat tracking (dynamic quantization grid) -----------------

_BEAT_TRACK_SR = 22050
_BEAT_TRACK_HOP = 512
_MIN_BEAT_TRACK_AUDIO_S = 3.0


def _extract_beat_times(
    wav_path: Path | str, enabled: Optional[bool] = None
) -> list[float] | None:
    """Extract beat times (seconds) from the audio via lazy librosa.

    Runs ``librosa.onset.onset_strength`` + ``librosa.beat.beat_track`` on
    the audio resampled to 22050 Hz mono (hop length 512), converts the
    beat frames to seconds, and sanitizes them (finite, strictly
    increasing, at least 4 beats spanning roughly 3 s of audio) through
    ``_sanitize_beat_times``. Gated by the ``USE_AUDIO_BEAT_TRACKING`` env
    toggle unless the caller overrides it. Never raises: returns ``None``
    when disabled, when librosa is unavailable, when the audio is shorter
    than ``_MIN_BEAT_TRACK_AUDIO_S``, or when no stable beat grid was
    found, so the caller can quantize on the fixed tempo grid instead.

    Args:
        wav_path: Path to the normalized mono 22050 Hz WAV.
        enabled: Optional per-request override. ``None`` (default) follows
            the ``USE_AUDIO_BEAT_TRACKING`` env setting; ``True``/``False``
            force the behavior regardless of the environment.

    The detected tempo itself is deliberately NOT returned: the converter's
    ``_reconcile_beats`` derives it from the beat intervals and reconciles
    it with the manual/estimated BPM.
    """
    if enabled is None:
        enabled = get_use_audio_beat_tracking()
    if not enabled:
        return None
    try:
        import librosa
        import numpy as np

        y, sr = librosa.load(str(wav_path), sr=_BEAT_TRACK_SR, mono=True)
        if y is None or y.size < int(_MIN_BEAT_TRACK_AUDIO_S * _BEAT_TRACK_SR):
            return None
        onset_envelope = librosa.onset.onset_strength(
            y=y, sr=sr, hop_length=_BEAT_TRACK_HOP
        )
        _tempo, beat_frames = librosa.beat.beat_track(
            onset_envelope=onset_envelope, sr=sr, hop_length=_BEAT_TRACK_HOP
        )
        frames = np.asarray(beat_frames)
        if frames.size == 0:
            return None
        times = librosa.frames_to_time(
            frames, sr=sr, hop_length=_BEAT_TRACK_HOP
        )
        return _sanitize_beat_times(times.tolist())
    except Exception:
        return None


def transcribe_wav(
    wav_path: Path | str,
    *,
    bpm: Optional[int] = None,
    time_signature: str = "4/4",
    instrument: str = "guitar",
    quantize: str = "16th",
    title: str = "Untitled",
    min_note_duration_s: Optional[float] = None,
    use_tuttut: bool = True,
    mode: str = "full",
    use_audio_beat_tracking: Optional[bool] = None,
    overtone_filter_enabled: Optional[bool] = None,
    drop_high_out_of_range_notes: Optional[bool] = None,
    max_guitar_fret_audio: Optional[int] = None,
    transcription_backend: Optional[str] = None,
    transcription_preset: Optional[str] = None,
    arrangement_mode: Optional[str] = None,
) -> ConversionResult:
    """Transcribe a mono 22050 Hz WAV into validated alphaTex.

    Args:
        wav_path: Path to the normalized WAV file.
        bpm: Target tempo; ``None`` = estimated from note onsets (librosa
            beat tracking) with fallback to the MIDI tempo map.
        time_signature: Target time signature like ``"4/4"``.
        instrument: ``"guitar"`` or ``"piano"``.
        quantize: ``"8th"`` or ``"16th"`` quantization grid.
        title: Score title used for the ``\\title`` header.
        min_note_duration_s: Ghost-note filter threshold in seconds;
            ``None`` = use the ``MIN_NOTE_DURATION_S`` env default.
        use_tuttut: Try tuttut's Viterbi fingering optimization for guitar.
        mode: ``"full"`` multi-voice arrangement or ``"lead"`` single-note
            melody extraction.
        use_audio_beat_tracking: Per-request override of the
            ``USE_AUDIO_BEAT_TRACKING`` env toggle (``None`` = env default).
        overtone_filter_enabled: Per-request override of the
            ``OVERTONE_FILTER_ENABLED`` env toggle (``None`` = env default).
        drop_high_out_of_range_notes: Per-request override of the
            ``DROP_HIGH_OUT_OF_RANGE_NOTES`` env toggle (``None`` = env
            default).
        max_guitar_fret_audio: Per-request override of the
            ``MAX_GUITAR_FRET_AUDIO`` env ceiling (``None`` = env default).
        transcription_backend: Per-request transcription backend id
            (``None`` = ``TRANSCRIPTION_BACKEND`` env default,
            ``"basic_pitch"``). Unknown ids raise ``ValueError``.
        transcription_preset: Per-request sensitivity preset id
            (``None`` = ``TRANSCRIPTION_PRESET`` env default,
            ``"balanced"``). Unknown ids raise ``ValueError``.
        arrangement_mode: Per-request override of the ``ARRANGEMENT_MODE``
            env toggle (``None`` = env default, ``"playable"``): the v3.2
            harmony- and playability-aware guitar arrangement. Must be
            ``"faithful"`` or ``"playable"``; anything else raises
            ``ValueError``. Piano output is unaffected.

    Returns:
        A ``ConversionResult`` whose alphaTex passed the validator. When
        ``SAVE_DEBUG_MIDI_DIR`` is configured, the raw unfiltered
        basic-pitch MIDI is saved there first and the export path (or its
        failure reason) is appended to ``warnings``.

    Raises:
        ValueError: For invalid caller-supplied parameters (mapped to 422).
        TranscriptionError: For internal transcription/conversion failures.
    """
    title = sanitize_title(title)

    # --- backend + sensitivity preset resolution (v2 Step 2) -----------------
    # Request-level overrides win over the TRANSCRIPTION_BACKEND /
    # TRANSCRIPTION_PRESET env defaults. Unknown ids raise ValueError
    # (mapped to 422 by the API layer); main.py pre-validates so this is
    # defense in depth for direct callers.
    backend_id = (
        get_default_transcription_backend()
        if transcription_backend is None
        else transcription_backend
    )
    preset_id = (
        get_default_transcription_preset()
        if transcription_preset is None
        else transcription_preset
    )
    backend = get_backend(backend_id)
    preset = get_preset(preset_id)

    try:
        midi_data = backend.transcribe_to_midi(wav_path, params=preset.params)
    except TranscriptionError:
        raise
    except Exception as exc:
        raise TranscriptionError(
            f"transcription backend '{backend_id}' failed: {exc}"
        ) from exc

    # Raw debug export (SAVE_DEBUG_MIDI_DIR): saved before ANY converter
    # filtering so missed notes can be attributed to basic-pitch itself
    # instead of the heuristic cleanup rules.
    debug_path, debug_error = _save_debug_midi(midi_data, title)

    # Dynamic quantization grid (Step 3.6): real beat times from the audio.
    # The request-level override wins over the env toggle; extraction never
    # raises; a None result falls back to the fixed grid.
    beat_tracking_enabled = (
        get_use_audio_beat_tracking()
        if use_audio_beat_tracking is None
        else use_audio_beat_tracking
    )
    beat_times = _extract_beat_times(wav_path, enabled=beat_tracking_enabled)

    # v3.2: arrangement mode resolution -- the AUDIO path resolves the
    # ARRANGEMENT_MODE env default (default "playable"); direct .mid/.midi
    # uploads and the piano-roll re-entry endpoint stay "faithful" unless
    # the request opts in.
    apply_arrangement = (
        get_arrangement_mode() if arrangement_mode is None else arrangement_mode
    )
    if apply_arrangement not in ("faithful", "playable"):
        raise ValueError(
            f"arrangement_mode must be 'faithful' or 'playable', got {apply_arrangement!r}"
        )

    result = convert_midi_to_validated_alphatex(
        midi_data,
        bpm=bpm,
        time_signature=time_signature,
        instrument=instrument,
        quantize=quantize,
        title=title,
        min_note_duration_s=min_note_duration_s,
        use_tuttut=use_tuttut,
        mode=mode,
        overtone_filter_enabled=overtone_filter_enabled,
        drop_high_out_of_range=drop_high_out_of_range_notes,
        max_fret_audio=max_guitar_fret_audio,
        beat_times=beat_times,
        arrangement=apply_arrangement,
    )
    if beat_times is None and beat_tracking_enabled:
        # Beat tracking was enabled (env default or request override) but
        # produced no usable grid (short or silent audio, no stable pulse,
        # or librosa unavailable).
        result.warnings.append(
            "Audio beat tracking found no usable beat grid (audio too "
            "short, silent, or no stable beat); quantized on the fixed "
            "tempo grid."
        )
    if debug_path is not None:
        result.warnings.append(
            f"Saved raw unfiltered basic-pitch MIDI to {debug_path} "
            "for debugging (SAVE_DEBUG_MIDI_DIR)."
        )
    if debug_error is not None:
        result.warnings.append(debug_error)
    # Surface the active engine/preset only when it deviates from the
    # server defaults, so A/B comparisons between runs are easy to spot.
    if (
        backend_id != get_default_transcription_backend()
        or preset_id != get_default_transcription_preset()
    ):
        result.warnings.append(
            f"Transcribed with backend '{backend.label}', preset '{preset_id}'."
        )
    return result


def convert_midi_to_validated_alphatex(
    midi: pretty_midi.PrettyMIDI | str | Path,
    *,
    bpm: Optional[int] = None,
    time_signature: str = "4/4",
    instrument: str = "guitar",
    quantize: str = "16th",
    title: str = "Untitled",
    min_note_duration_s: Optional[float] = None,
    use_tuttut: bool = True,
    mode: str = "full",
    overtone_filter_enabled: Optional[bool] = None,
    drop_high_out_of_range: Optional[bool] = None,
    max_fret_audio: Optional[int] = None,
    beat_times: Optional[Sequence[float]] = None,
    skip_cleanup: bool = False,
    arrangement: Optional[str] = None,
) -> ConversionResult:
    """Convert a PrettyMIDI object (or ``.mid`` path) into validated alphaTex.

    This is the shared conversion + validation stage of the pipeline: it
    applies the environment-tuned quality knobs (ghost/velocity filters,
    overtone suppression, chord limits, BPM folding range, mode) and gates the
    result with the deterministic ``alphatex_validator``. Used both by
    :func:`transcribe_wav` (after ONNX transcription) and by the direct
    ``.mid``/``.midi`` upload path, which skips ffmpeg and basic-pitch.

    Args:
        overtone_filter_enabled: ``None`` (default) follows the
            ``OVERTONE_FILTER_ENABLED`` env setting (the audio/basic-pitch
            path, where faint +12/+19/+24 ghosts are transcription
            artifacts). The direct MIDI upload path passes ``False``:
            intentional soft octave voicings in clean MIDI files must
            never be deleted.
        drop_high_out_of_range: ``None`` (default) follows the
            ``DROP_HIGH_OUT_OF_RANGE_NOTES`` env setting (the audio path,
            where pitches above the guitar range are overtone artifacts
            and are dropped instead of octave-folded). The direct MIDI
            upload path passes ``False``: intentional high notes in clean
            MIDI files are real and are octave-folded into range.
        max_fret_audio: Optional upper fret ceiling (high E string) for the
            audio path. ``None`` (default) resolves to the
            ``MAX_GUITAR_FRET_AUDIO`` env setting -- but only when
            high-note dropping is enabled, so the direct MIDI upload path
            (``drop_high_out_of_range=False``) never drops high-fret notes
            and keeps octave folding. An explicit integer overrides the env
            value.
        beat_times: Optional audio beat times in seconds, extracted from the
            WAV by :func:`transcribe_wav` (Step 3.6). When supplied,
            quantization snaps notes onto that dynamic beat-synchronous
            grid, reconciled with ``bpm`` at ~0.5x/1x/2x (or folded into the
            preferred range when ``bpm`` is None); the ``\\tempo`` header
            keeps the exact manual ``bpm`` whenever it reconciles. The
            direct ``.mid``/``.midi`` upload path never passes this and
            keeps the fixed grid.
        skip_cleanup: Bypass every destructive pre-quantization denoising
            stage so the input notes are the source of truth (v3.1 piano
            roll re-entry, ``POST /api/notes-to-alphatex``). The audio
            transcription path never sets this. The returned
            ``ConversionResult.notes`` then contains the input notes
            unchanged.
        arrangement: ``None`` (default) keeps the converter's "faithful"
            historical behavior; ``"playable"`` / ``"faithful"`` are
            forwarded verbatim to the converter. The AUDIO path env
            default (``ARRANGEMENT_MODE``, ``"playable"``) is resolved by
            :func:`transcribe_wav`, not here, so direct ``.mid`` uploads
            and the piano-roll re-entry endpoint stay deterministic.

    Raises:
        ValueError: For invalid caller-supplied parameters (mapped to 422).
        TranscriptionError: For internal conversion failures or output that
            fails validation.
    """
    title = sanitize_title(title)
    apply_overtone_filter = (
        get_overtone_filter_enabled()
        if overtone_filter_enabled is None
        else overtone_filter_enabled
    )
    apply_drop_high = (
        get_drop_high_out_of_range_notes()
        if drop_high_out_of_range is None
        else drop_high_out_of_range
    )
    # The audio fret ceiling only bites when high notes are being dropped
    # (the audio-path behavior); the direct MIDI upload path keeps octave
    # folding and is never affected by MAX_GUITAR_FRET_AUDIO.
    apply_max_fret_audio = (
        max_fret_audio
        if max_fret_audio is not None
        else (get_max_guitar_fret_audio() if apply_drop_high else None)
    )
    try:
        result = convert_midi_to_alphatex(
            midi,
            bpm=bpm,
            time_signature=time_signature,
            instrument=instrument,
            quantize=quantize,
            title=title,
            min_note_duration_s=(
                min_note_duration_s
                if min_note_duration_s is not None
                else get_min_note_duration_s()
            ),
            min_note_velocity=get_min_note_velocity(),
            same_pitch_merge_gap_s=get_same_pitch_merge_gap_ms() / 1000.0,
            max_chord_voices=get_max_chord_voices(),
            max_chord_fret_span=get_max_chord_fret_span(),
            bpm_preferred_min=get_bpm_preferred_min(),
            bpm_preferred_max=get_bpm_preferred_max(),
            use_tuttut=use_tuttut,
            mode=mode,
            overtone_filter_enabled=apply_overtone_filter,
            overtone_onset_window_s=get_overtone_onset_window_ms() / 1000.0,
            overtone_velocity_ratio=get_overtone_velocity_ratio(),
            overtone_sustain_velocity_ratio=get_overtone_sustain_velocity_ratio(),
            lead_cluster_window_s=get_lead_cluster_window_ms() / 1000.0,
            max_fret_audio=apply_max_fret_audio,
            drop_high_out_of_range=apply_drop_high,
            beat_times=list(beat_times) if beat_times is not None else None,
            skip_cleanup=skip_cleanup,
            arrangement=("faithful" if arrangement is None else arrangement),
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