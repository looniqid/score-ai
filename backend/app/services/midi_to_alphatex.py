"""MIDI -> alphaTex converter for Score-AI (Steps 2 + 3.3).

Single-instrument, CPU-friendly, TensorFlow-free pipeline:

1. Load a ``pretty_midi.PrettyMIDI`` (object or ``.mid`` file).
2. Denoise: drop ghost notes shorter than ``min_note_duration_s`` and notes
   softer than ``min_note_velocity``.
3. Merge same-pitch note fragments separated by small gaps (``basic-pitch``
   often re-onsets sustained notes) so they become single held notes.
3b. Optionally drop weak harmonic overtones (+12/+19/+24 semitones above a
   louder fundamental, both near the onset and delayed while the
   fundamental is still sounding) and, in ``"lead"`` mode, reduce the
   input to a clean single-note melody line (weighted melody scoring per
   onset cluster, with a configurable ~50 ms clustering window so rolled
   arpeggio smears do not leave bass accompaniment behind while fast
   ornaments survive). On the audio path an optional upper fret ceiling
   (``max_fret_audio``) drops high-fret ghost artifacts before quantization.
4. Quantize onsets/ends onto a 1/8 or 1/16 grid at the target BPM. When the
   BPM is omitted it is estimated from note onsets via
   ``librosa.beat.beat_track`` with half-time/double-time folding into a
   preferred BPM range and beat-1 phase alignment; a manual ``bpm`` is never
   folded. Short/degenerate inputs fall back to the MIDI tempo map.
5. Guitar mode: clamp pitches into the playable range, deduplicate pitches
   that collapse onto each other after octave clamping, cap chords at
   ``max_chord_voices`` voices (bass + melody + strongest first), and prune
   inner voices whose fret span exceeds ``max_chord_fret_span`` (open
   strings excluded from the span). In ``"lead"`` mode a strict single-note
   pass (after quantization and clamping, before onset clipping, using the
   same weighted melody scorer as the pre-quantization extraction)
   guarantees one note per grid slot, so lead mode can never emit chords,
   duplicate pitches, or fret-span warnings.
6. Pack the quantized notes into measures: gaps become rests, sustained
   notes crossing later onsets continue as ties (``-.string``) in guitar
   mode instead of being re-struck (piano mode re-articulates), durations
   use ``{d}``/``{dd}`` dots instead of tie chains where possible, and
   notes crossing barlines split with ties.
7. Guitar fingering: ``fret.string`` positions via ``tuttut`` (Viterbi) when
   available, with a deterministic first-position fallback. Newly struck
   notes never share a string with a held (tied) note: they are re-fingered
   onto a free string, or the held note's tie is terminated first.
8. Emit alphaTex in the exact dialect enforced by ``alphatex_validator.py``.

The alphaTex string is the single source of truth for the frontend
(AGENTS.md constraint 3); raw ``.mid`` data is never sent to alphaTab.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from fractions import Fraction
from pathlib import Path

import pretty_midi

from app.services.alphatex_validator import MAX_FRET

GRID_CHOICES = {"8th": 2, "16th": 4}
GUITAR_PROGRAM = 25
PIANO_PROGRAM = 1
# alphaTex string numbering: 1 = high E (thinnest), 6 = low E (thickest).
GUITAR_OPEN_STRINGS = {1: 64, 2: 59, 3: 55, 4: 50, 5: 45, 6: 40}
MIN_GUITAR_PITCH = GUITAR_OPEN_STRINGS[6]
MAX_GUITAR_PITCH = GUITAR_OPEN_STRINGS[1] + MAX_FRET
DEFAULT_BPM = 120
PITCH_NAMES = ("c", "c#", "d", "d#", "e", "f", "f#", "g", "g#", "a", "a#", "b")
_DOTS_SUFFIX = ("", "{d}", "{dd}")
# Re-fingered notes (avoiding a still-sounding held note) never exceed this
# fret and never jump more than _MAX_FRET_JUMP above their natural position;
# placements outside these guards are rejected so the held tie is terminated
# with a re-strike instead of pushing new notes into absurd high positions.
_FREE_FINGERING_MAX_FRET = 12
_MAX_FRET_JUMP = 5
# Weighted lead-melody scoring (mode="lead"): pitch prefers the top voice,
# velocity/duration prefer strong held notes over brief glitches, and the
# continuity term prefers stepwise motion (intervals <= 7 semitones) over
# sudden jumps (>= 12 semitones) relative to the previously selected melody
# pitch. Fixed module constants (deterministic, not env-tunable) so lead
# extraction behaves identically everywhere.
_LEAD_WEIGHT_PITCH = 0.40
_LEAD_WEIGHT_VELOCITY = 0.30
_LEAD_WEIGHT_DURATION = 0.20
_LEAD_WEIGHT_CONTINUITY = 0.10
# Score multiplier applied to a candidate exactly 12/19/24 semitones above
# another candidate in the same cluster/slot that is BOTH stronger (louder)
# AND longer: weak, brief overtone leaks lose to the real melody, while a
# loud, shorter high melody note still beats a softer, longer bass note.
_LEAD_OVERTONE_PENALTY = 0.3


@dataclass
class ConversionResult:
    """Result of a MIDI -> alphaTex conversion."""

    alphatex: str
    warnings: list[str] = field(default_factory=list)
    bpm: int = DEFAULT_BPM


@dataclass
class _RawNote:
    """A collected MIDI note (seconds, before quantization)."""

    start: float
    end: float
    pitch: int
    velocity: int


@dataclass
class _QNote:
    """A quantized note: ``end`` is in grid units (exclusive)."""

    pitch: int
    end: int
    velocity: int


@dataclass
class _Event:
    """A quantized chord event: one or more notes starting together."""

    start: int  # grid units from t=0 (inclusive)
    notes: tuple[_QNote, ...]  # sorted by pitch


@dataclass
class _ActiveSpan:
    """A sounding note during segment slicing (drives guitar ties)."""

    pitch: int
    start: int
    end: int
    velocity: int
    string: int
    fret: int


@dataclass
class _SegmentNote:
    """One note inside a rendered beat (``tie`` renders as ``-.string``)."""

    pitch: int
    string: int
    fret: int
    tie: bool
    velocity: int


@dataclass
class _Segment:
    """One rendered beat covering ``units`` grid units starting at ``start``.

    ``base`` is the power-of-two part of the duration and ``dots`` the
    augmentation-dot count; the covered units are ``_dot_units(base, dots)``.
    """

    start: int
    units: int
    base: int
    dots: int
    content: tuple[_SegmentNote, ...]


def convert_midi_to_alphatex(
    midi: pretty_midi.PrettyMIDI | str | Path,
    *,
    bpm: int | None = None,
    time_signature: str = "4/4",
    instrument: str = "guitar",
    quantize: str = "16th",
    title: str = "Untitled",
    min_note_duration_s: float = 0.06,
    use_tuttut: bool = True,
    min_note_velocity: int = 0,
    same_pitch_merge_gap_s: float = 0.06,
    max_chord_voices: int = 6,
    max_chord_fret_span: int = 5,
    bpm_preferred_min: float = 55,
    bpm_preferred_max: float = 160,
    mode: str = "full",
    overtone_filter_enabled: bool = False,
    overtone_onset_window_s: float = 0.05,
    overtone_velocity_ratio: float = 0.85,
    overtone_sustain_velocity_ratio: float = 1.0,
    lead_cluster_window_s: float = 0.05,
    max_fret_audio: int | None = None,
    drop_high_out_of_range: bool = False,
) -> ConversionResult:
    """Convert a (transcribed) MIDI into a validated alphaTex document.

    Args:
        midi: A ``pretty_midi.PrettyMIDI`` object or a path to a ``.mid`` file.
        bpm: Target tempo. When ``None`` it is estimated from note onsets
            (librosa beat tracking) with half/double-time folding into the
            preferred range; a manual value is never folded.
        time_signature: Target time signature like ``"4/4"`` or ``"3/4"``.
        instrument: ``"guitar"`` (fret.string TAB) or ``"piano"`` (pitched notes).
        quantize: ``"8th"`` or ``"16th"`` quantization grid.
        title: Score title used for the ``\\title`` header.
        min_note_duration_s: Ghost-note filter threshold in seconds.
        use_tuttut: Try tuttut's Viterbi fingering optimization for guitar.
        min_note_velocity: Drop notes softer than this velocity (0-127, 0 = off).
        same_pitch_merge_gap_s: Merge same-pitch fragments with gaps up to this.
        max_chord_voices: Cap simultaneous notes per beat (1-6, guitar).
        max_chord_fret_span: Prune chords whose fretted-note span exceeds this
            (open strings are excluded from the span).
        bpm_preferred_min / bpm_preferred_max: Folding range for estimated BPM.
        mode: ``"full"`` keeps the multi-voice arrangement; ``"lead"`` extracts
            a clean single-note melody line (weighted melody scoring per
            onset cluster: pitch, velocity, duration, and stepwise
            continuity) without chord stacking or tie walls.
        overtone_filter_enabled: Drop weak harmonic overtones that start within
            ``overtone_onset_window_s`` of a louder fundamental exactly 12, 19,
            or 24 semitones below and have velocity at or below
            ``overtone_velocity_ratio`` times the fundamental's velocity.
        overtone_onset_window_s: Overtone onset window in seconds.
        overtone_velocity_ratio: Weak-overtone velocity ratio 0-1.5.
        overtone_sustain_velocity_ratio: Delayed-sustain overtone velocity
            ratio 0-1.5. A +12/+19/+24 candidate that starts *after* the
            onset window but strictly inside the fundamental's sounding
            span (``fund.start < cand.start < fund.end``) is dropped when
            its velocity is at or below this ratio times the fundamental's
            velocity; the strict upper bound keeps legitimate consecutive
            octave notes (starting exactly at the fundamental's end) safe.
        lead_cluster_window_s: Onset clustering window for lead-melody
            extraction in seconds (default 0.05). Rolled arpeggios smear
            their onsets over tens of milliseconds, but the tighter 50 ms
            default keeps fast ornaments (hammer-ons, slides) from being
            merged away.
        max_fret_audio: Optional upper fret ceiling on the high E string for
            the audio transcription path (guitar only). When set, notes
            above MIDI ``64 + max_fret_audio`` are dropped before
            quantization with a warning count (high-fret ghost artifacts
            instead of octave-folded wrong pitches). ``None`` (clean MIDI
            uploads) keeps the full 0-22 fret range with octave folding.
        drop_high_out_of_range: Drop notes above the guitar range (MIDI
            40-86) instead of octave-folding them down. Use on the audio
            transcription path, where pitches above MIDI 86 are almost
            always overtone artifacts; clean MIDI uploads keep octave
            folding.

    Returns:
        A ``ConversionResult`` with the alphaTex source and human readable warnings.

    Raises:
        ValueError: For invalid arguments.
    """
    warnings: list[str] = []

    if instrument not in ("guitar", "piano"):
        raise ValueError(f"instrument must be 'guitar' or 'piano', got {instrument!r}")
    if mode not in ("full", "lead"):
        raise ValueError(f"mode must be 'full' or 'lead', got {mode!r}")
    if quantize not in GRID_CHOICES:
        raise ValueError(f"quantize must be one of {sorted(GRID_CHOICES)}, got {quantize!r}")
    grid = GRID_CHOICES[quantize]
    ts_num, ts_den = _parse_time_signature(time_signature)

    if isinstance(midi, pretty_midi.PrettyMIDI):
        pm = midi
    else:
        pm = pretty_midi.PrettyMIDI(str(midi))

    # --- note clean-up (ghosts, weak overtones, fragmented repeats) --------
    notes = _collect_notes(pm, warnings)
    kept_notes = [n for n in notes if n.end - n.start >= min_note_duration_s]
    ghost_count = len(notes) - len(kept_notes)
    if ghost_count:
        warnings.append(
            f"Removed {ghost_count} ghost notes shorter than {min_note_duration_s}s."
        )
    if min_note_velocity > 0:
        strong_notes = [n for n in kept_notes if n.velocity >= min_note_velocity]
        weak_count = len(kept_notes) - len(strong_notes)
        if weak_count:
            warnings.append(f"Removed {weak_count} notes with velocity below {min_note_velocity}.")
        kept_notes = strong_notes
    merged_notes = _merge_same_pitch_notes(kept_notes, same_pitch_merge_gap_s)
    merge_count = len(kept_notes) - len(merged_notes)
    if merge_count > 0:
        warnings.append(
            f"Merged {merge_count} same-pitch note fragments with gaps "
            f"under {same_pitch_merge_gap_s}s."
        )

    # --- audio-path upper fret ceiling (MAX_GUITAR_FRET_AUDIO) --------------
    if max_fret_audio is not None and instrument == "guitar":
        merged_notes = _drop_above_audio_fret_ceiling(
            merged_notes, max_fret_audio, warnings
        )

    # --- harmonic overtone suppression (pre-quantization, Step 3.4) ---------
    if overtone_filter_enabled:
        merged_notes = _suppress_overtones(
            merged_notes,
            overtone_onset_window_s,
            overtone_velocity_ratio,
            overtone_sustain_velocity_ratio,
            warnings,
        )

    # --- lead melody extraction (Step 3.4) ----------------------------------
    if mode == "lead":
        merged_notes = _extract_lead_melody(
            merged_notes, warnings, lead_cluster_window_s
        )

    # --- tempo --------------------------------------------------------------
    if bpm is not None:
        # Manual tempo: never folded and never phase-shifted.
        resolved_bpm = int(bpm)
        offset_s = 0.0
    else:
        estimate = _estimate_bpm_beat_track(
            merged_notes, bpm_preferred_min, bpm_preferred_max, warnings
        )
        if estimate is not None:
            resolved_bpm, offset_s = estimate
        else:
            resolved_bpm = _estimate_bpm(pm, warnings)
            offset_s = 0.0
    if not 20 <= resolved_bpm <= 400:
        raise ValueError(f"bpm {resolved_bpm} is outside the supported range 20-400")

    # --- quantization + guitar chord sanity ---------------------------------
    events = _quantize_events(
        merged_notes, resolved_bpm, grid, offset_s, instrument, mode, warnings
    )
    if instrument == "guitar":
        _clamp_pitches_to_guitar(
            events, warnings, drop_high=drop_high_out_of_range
        )
    if mode == "lead":
        # Strict single-note enforcement: even after the pre-quantization
        # lead extraction, quantization can snap two nearby onsets onto the
        # same grid slot. Keeping exactly one note guarantees lead mode can
        # never emit chords, duplicate pitches, or fret-span warnings. This
        # runs BEFORE lead-mode onset clipping so the slot competition sees
        # real pre-clip durations (clipping first would equalize every
        # overlapping note's duration and mute the duration weight and the
        # overtone-penalty duration check).
        _enforce_single_note(events, warnings)
        _clip_notes_at_next_onset(events, warnings)
    if instrument == "guitar":
        _dedupe_event_pitches(events, warnings)
        _select_voices(events, max_chord_voices, warnings)
        _prune_wide_chords(events, max_chord_fret_span, warnings)

    measure_units_frac = Fraction(4 * ts_num * grid, ts_den)
    if measure_units_frac.denominator != 1:
        raise ValueError(
            f"time signature {ts_num}/{ts_den} cannot be represented exactly "
            f"on a 1/{4 * grid} note grid"
        )
    measure_units = int(measure_units_frac)
    max_units = 4 * grid  # whole note

    # --- guitar fingering (tuttut or deterministic fallback) ----------------
    fingerings: dict[int, dict[int, tuple[int, int]]] = {}
    if instrument == "guitar" and events:
        if use_tuttut:
            tuttut_result, tuttut_reason = _tuttut_fingerings(
                events, resolved_bpm, grid
            )
            if tuttut_result is None:
                fallback = (
                    "tuttut fingering optimization unavailable; "
                    "used the deterministic fret-distance fallback"
                )
                if tuttut_reason:
                    fallback += f" ({tuttut_reason})"
                warnings.append(fallback + ".")
            else:
                fingerings = tuttut_result
                if tuttut_reason:
                    # Partial alignment: only the re-voiced events fall
                    # back to the deterministic fret-distance fingering
                    # in the per-event loop below; the aligned events keep
                    # tuttut's optimization.
                    warnings.append(tuttut_reason + ".")
        for ev in events:
            mapping = fingerings.get(ev.start) or _first_position_mapping(
                tuple(n.pitch for n in ev.notes), warnings
            )
            if len(mapping) != len(ev.notes):
                ev.notes = tuple(n for n in ev.notes if n.pitch in mapping)
            fingerings[ev.start] = mapping

    # --- segmentation: ties, dotted durations, barlines ----------------------
    segments = _build_segments(
        events, fingerings, measure_units, max_units, instrument, warnings
    )
    _enforce_unique_strings(segments, instrument, warnings)
    measures = _build_measures(segments, measure_units, grid, instrument)

    total_units = segments[-1].start + segments[-1].units if segments else 0
    n_measures = len(measures)
    if not segments:
        warnings.append("No notes detected in the MIDI; the score contains only rests.")
    elif n_measures * measure_units > total_units:
        warnings.append(
            f"Final measure padded with rests to complete the {ts_num}/{ts_den} time signature."
        )

    program = GUITAR_PROGRAM if instrument == "guitar" else PIANO_PROGRAM
    header = (
        f'\\title "{_escape_title(title)}"\n'
        f"\\tempo {resolved_bpm}\n"
        f"\\ts {ts_num} {ts_den}\n"
        f"\\instrument {program}\n"
        "."
    )
    body = " |\n".join(measures)
    return ConversionResult(alphatex=f"{header}\n{body}", warnings=warnings, bpm=resolved_bpm)


def _parse_time_signature(time_signature: str) -> tuple[int, int]:
    """Parse a ``"N/D"`` time signature string."""
    try:
        num_s, den_s = time_signature.split("/")
        num, den = int(num_s), int(den_s)
    except (AttributeError, ValueError):
        raise ValueError(f"invalid time_signature {time_signature!r}, expected 'N/D' like '4/4'") from None
    if not 1 <= num <= 64 or den not in (1, 2, 4, 8, 16, 32, 64):
        raise ValueError(f"invalid time_signature {time_signature!r}")
    return num, den


def _estimate_bpm(pm: pretty_midi.PrettyMIDI, warnings: list[str]) -> int:
    """Estimate the target BPM from the MIDI tempo map (fallback path)."""
    tempos = pm.get_tempo_changes()[1]
    if len(tempos):
        bpm = int(round(float(tempos[0])))
        warnings.append(f"Estimated BPM {bpm} from the MIDI tempo map.")
        return bpm
    warnings.append(f"No tempo information found in the MIDI; using the default {DEFAULT_BPM} BPM.")
    return DEFAULT_BPM


def _fold_bpm(bpm: float, preferred_min: float, preferred_max: float) -> tuple[int, bool]:
    """Fold a raw BPM estimate into the preferred range (half/double-time).

    At most two doubling/halving steps are applied. Returns
    ``(folded_bpm, was_folded)``.
    """
    if preferred_min >= preferred_max:
        return int(round(bpm)), False
    folded = False
    for _ in range(2):
        if bpm < preferred_min:
            bpm *= 2.0
            folded = True
        elif bpm > preferred_max:
            bpm /= 2.0
            folded = True
        else:
            break
    return int(round(bpm)), folded


def _estimate_bpm_beat_track(
    notes: list[_RawNote],
    preferred_min: float,
    preferred_max: float,
    warnings: list[str],
) -> tuple[int, float] | None:
    """Estimate ``(bpm, phase_offset_s)`` from note onsets via librosa.

    Builds a velocity-weighted onset envelope from the (already cleaned and
    merged) notes and runs ``librosa.beat.beat_track``. The raw tempo is
    folded into the preferred BPM range to correct half-time/double-time
    estimates, and the detected first-beat phase is returned so quantization
    can align onsets to the beat grid. Returns ``None`` (never raises) when
    the input is too short/degenerate or librosa is unavailable, so callers
    can fall back to tempo-map estimation.
    """
    if len(notes) < 8:
        return None
    starts = [n.start for n in notes]
    if max(starts) - min(starts) < 4.0:
        return None
    try:
        import numpy as np
        import librosa
    except Exception:
        return None

    frame_rate = 100.0  # 10 ms onset-envelope frames
    n_frames = int((max(n.end for n in notes) + 1.0) * frame_rate) + 2
    envelope = np.zeros(n_frames, dtype=np.float32)
    for note in notes:
        idx = int(round(note.start * frame_rate))
        if 0 <= idx < n_frames:
            envelope[idx] += max(0.25, note.velocity / 127.0)

    try:
        tempo, beats = librosa.beat.beat_track(
            onset_envelope=envelope, sr=int(frame_rate), hop_length=1
        )
    except Exception:
        return None

    # NumPy 2.x may return 0-d arrays / arrays of size 1 for the tempo.
    try:
        raw_bpm = float(np.asarray(tempo).item())
    except Exception:
        return None
    if not math.isfinite(raw_bpm) or raw_bpm <= 0:
        return None

    bpm, folded = _fold_bpm(raw_bpm, preferred_min, preferred_max)
    if not 20 <= bpm <= 400:
        return None

    offset = 0.0
    try:
        beat_frames = np.asarray(beats)
        if beat_frames.size:
            first_beat_s = float(beat_frames[0]) / frame_rate  # hop_length == 1
            beat_period = 60.0 / bpm
            # Phase within one beat period; early pickup notes are clamped
            # to grid unit 0 during quantization so nothing goes negative.
            offset = first_beat_s % beat_period
    except Exception:
        offset = 0.0

    note = f"Estimated BPM {bpm} from note onsets (librosa beat tracking)"
    if folded:
        note += (
            f"; folded from {raw_bpm:.0f} to stay within the preferred "
            f"{int(preferred_min)}-{int(preferred_max)} BPM range"
        )
    warnings.append(note + ".")
    return bpm, offset


def _collect_notes(pm: pretty_midi.PrettyMIDI, warnings: list[str]) -> list[_RawNote]:
    """Collect notes (with velocity) from the (single) non-drum instrument."""
    instruments = [i for i in pm.instruments if not i.is_drum and i.notes]
    if not instruments:
        return []
    if len(instruments) > 1:
        warnings.append(
            f"Merged {len(instruments)} non-drum MIDI tracks into a single-instrument score."
        )
    notes = [
        _RawNote(
            start=float(n.start),
            end=float(n.end),
            pitch=int(n.pitch),
            velocity=int(n.velocity),
        )
        for inst in instruments
        for n in inst.notes
    ]
    notes.sort(key=lambda n: (n.start, n.pitch))
    return notes


def _merge_same_pitch_notes(notes: list[_RawNote], gap_s: float) -> list[_RawNote]:
    """Stitch same-pitch note fragments back into single sustained notes.

    ``basic-pitch`` often re-onsets a sustained note as several short
    fragments; any two consecutive same-pitch notes whose gap (or overlap)
    is at most ``gap_s`` are merged into one note spanning both, keeping the
    stronger velocity. This must run *before* quantization so fragmented
    onsets do not skew BPM estimation or produce re-struck chords.
    """
    by_pitch: dict[int, list[_RawNote]] = {}
    for note in notes:
        by_pitch.setdefault(note.pitch, []).append(note)

    merged: list[_RawNote] = []
    for pitch in sorted(by_pitch):
        group = sorted(by_pitch[pitch], key=lambda n: n.start)
        current = _RawNote(
            start=group[0].start, end=group[0].end,
            pitch=pitch, velocity=group[0].velocity,
        )
        for nxt in group[1:]:
            if nxt.start - current.end <= gap_s:
                current.end = max(current.end, nxt.end)
                current.velocity = max(current.velocity, nxt.velocity)
            else:
                merged.append(current)
                current = _RawNote(
                    start=nxt.start, end=nxt.end,
                    pitch=pitch, velocity=nxt.velocity,
                )
        merged.append(current)
    merged.sort(key=lambda n: (n.start, n.pitch))
    return merged


def _drop_above_audio_fret_ceiling(
    notes: list[_RawNote], max_fret: int, warnings: list[str]
) -> list[_RawNote]:
    """Drop notes above ``64 + max_fret`` on the audio transcription path.

    The high E string open is MIDI 64, so the ceiling is fret ``max_fret``
    on string 1 (fret 12 -> MIDI 76, fret 22 -> MIDI 86). On real guitar
    audio, notes above a lowered ceiling are almost always high-fret
    ghost/overtone artifacts; dropping them (with a warning count) keeps
    them from winning lead-cluster slots or being octave-folded into wrong
    pitches. Runs before overtone suppression and lead extraction so the
    real melody note of an affected slot survives; direct ``.mid``/``.midi``
    uploads never pass a ceiling and keep octave folding.
    """
    ceiling = GUITAR_OPEN_STRINGS[1] + max_fret
    kept = [n for n in notes if n.pitch <= ceiling]
    dropped = len(notes) - len(kept)
    if dropped:
        warnings.append(
            f"Dropped {dropped} notes above MIDI {ceiling} "
            f"(fret >{max_fret} on the high E string) as likely "
            "high-fret artifacts."
        )
    return kept


# Overtone harmonics (exactly +12, +19, or +24 semitones above a
# fundamental) that basic-pitch often reports alongside the played note; the
# faint double-octave (+24) ghost shows up on bright fingerstyle recordings.
_OVERTONE_INTERVALS = (12, 19, 24)


def _suppress_overtones(
    notes: list[_RawNote],
    window_s: float,
    velocity_ratio: float,
    sustain_velocity_ratio: float,
    warnings: list[str],
) -> list[_RawNote]:
    """Drop weak harmonic overtones (+12 / +19 / +24 semitones) before
    quantization.

    ``basic-pitch`` frequently reports a faint octave (or 12th, or double
    octave) alongside the actually played note. A higher note is dropped only
    when one of these holds, so legitimate strong octaves are never removed:

    * near-simultaneous: its onset is within ``window_s`` of the lower note's
      onset -- checked symmetrically (``abs``), because basic-pitch can
      trigger the +12/+19/+24 ghost slightly *before* the fundamental -- and
      its velocity is at most ``velocity_ratio`` times the lower note's
      velocity;
    * delayed sustain: it starts *after* the onset window but strictly while
      the fundamental is still sounding (``fund.start < cand.start <
      fund.end`` -- the strict upper bound keeps legitimate consecutive
      octave notes that start exactly at the fundamental's end safe) and its
      velocity is at most ``sustain_velocity_ratio`` times the fundamental's
      velocity. Decaying partials keep leaking out of a ringing string
      hundreds of milliseconds after the attack.

    Notes are evaluated as fundamentals in ascending ``(pitch, start)`` order
    so the lowest fundamental claims its overtones first, and a dropped
    overtone never acts as a fundamental itself.
    """
    if not notes:
        return notes
    ordered = sorted(notes, key=lambda n: (n.pitch, n.start))
    dropped: set[int] = set()  # ids of _RawNote objects marked for removal
    sustain_count = 0
    for i, fund in enumerate(ordered):
        if id(fund) in dropped:
            continue  # a dropped overtone is not a fundamental itself
        for j in range(i + 1, len(ordered)):
            cand = ordered[j]
            interval = cand.pitch - fund.pitch
            if interval > _OVERTONE_INTERVALS[-1]:
                break  # ordered by pitch: no further overtone candidates
            if interval not in _OVERTONE_INTERVALS:
                continue
            if id(cand) in dropped:
                continue
            if abs(cand.start - fund.start) <= window_s:
                # Near-simultaneous ghost: judged by the (stricter)
                # onset-window ratio only, so a loud doubled octave survives.
                if cand.velocity <= velocity_ratio * fund.velocity:
                    dropped.add(id(cand))
                continue
            if (
                fund.start < cand.start < fund.end
                and cand.velocity <= sustain_velocity_ratio * fund.velocity
            ):
                dropped.add(id(cand))
                sustain_count += 1
    if dropped:
        near_count = len(dropped) - sustain_count
        segments: list[str] = []
        if near_count:
            segments.append(
                f"{near_count} weak harmonic overtones (+12/+19/+24 "
                f"semitones within {int(round(window_s * 1000))} ms of a "
                "louder fundamental)"
            )
        if sustain_count:
            segments.append(
                f"{sustain_count} delayed sustain harmonic overtones "
                "(+12/+19/+24 semitones triggered while the fundamental "
                "was still sounding)"
            )
        warnings.append("Suppressed " + "; also suppressed ".join(segments) + ".")
    return [n for n in notes if id(n) not in dropped]


def _extract_lead_melody(
    notes: list[_RawNote], warnings: list[str], window_s: float = 0.05
) -> list[_RawNote]:
    """Reduce the input to a clean single-note melody line (lead mode).

    Notes whose onsets fall within ``window_s`` of each other are treated as
    one cluster (one strummed chord / one rolled arpeggio / one onset smear);
    one note per cluster survives, chosen by :func:`_pick_lead_candidate`
    (weighted pitch / velocity / duration / continuity scoring) instead of a
    naive "highest pitch wins", so a leaked overtone spike loses to the real
    melody while genuine high melody notes still win. The previously picked
    melody pitch feeds the continuity term. The default 50 ms window
    (env ``LEAD_CLUSTER_WINDOW_MS``) collapses rolled arpeggio smears onto
    their melody note while keeping fast ornaments (hammer-ons, slides)
    separate. The melody then flows through the normal quantization,
    fingering, and validator pipeline, where ``_enforce_single_note``
    guarantees the final grid holds one note per slot even if quantization
    snaps two clusters together.
    """
    if not notes:
        return notes
    melody: list[_RawNote] = []
    cluster: list[_RawNote] = []
    cluster_end = notes[0].start + window_s
    prev_pitch: int | None = None
    for note in notes:
        if note.start > cluster_end and cluster:
            picked = _pick_lead_note(cluster, prev_pitch)
            melody.append(picked)
            prev_pitch = picked.pitch
            cluster = []
            cluster_end = note.start + window_s
        cluster.append(note)
        cluster_end = max(cluster_end, note.start + window_s)
    if cluster:
        picked = _pick_lead_note(cluster, prev_pitch)
        melody.append(picked)
        prev_pitch = picked.pitch
    if len(melody) < len(notes):
        warnings.append(
            f"Lead melody mode: kept {len(melody)} of {len(notes)} notes "
            "(weighted melody scoring per onset cluster: pitch, velocity, "
            "duration, and stepwise continuity)."
        )
    return melody


def _pick_lead_note(
    cluster: list[_RawNote], prev_pitch: int | None
) -> _RawNote:
    """Pick the melody note of one onset cluster via the weighted scorer."""
    metrics = [(n.pitch, n.velocity, n.end - n.start) for n in cluster]
    return cluster[_pick_lead_candidate(metrics, prev_pitch)]


def _pick_lead_candidate(
    candidates: list[tuple[int, int, float]], prev_pitch: int | None
) -> int:
    """Index of the best melody candidate in one cluster / grid slot.

    Each candidate is ``(pitch, velocity, duration)``. The score combines:

    * pitch preference, min-max normalized within the slot, so the
      top-voice preference stays clear;
    * velocity normalized against the loudest candidate (``vel / max_vel``,
      not min-max: a two-note slot would stretch a vel 100 vs 98 noise
      difference into 1.0 vs 0.0);
    * duration normalized against the longest candidate (``dur / max_dur``,
      same guard against tiny-difference stretching; longer notes beat
      brief glitches);
    * a continuity bonus relative to ``prev_pitch`` (the previously
      selected melody pitch): 1.0 for intervals <= 7 semitones, 0.5 for
      8-11, and 0.0 for sudden jumps >= 12 semitones. The first slot has
      no previous pitch, so the term contributes equally (0.0) to all.

    A candidate exactly 12/19/24 semitones above another candidate that is
    both stronger (louder) AND longer gets its score multiplied by
    ``_LEAD_OVERTONE_PENALTY``: weak, brief overtone leaks lose to the real
    melody, while a loud but shorter high melody note still beats a softer,
    longer ringing bass note (the penalty needs the lower note to be BOTH
    stronger and longer, because bass accompaniment naturally rings longer
    than melody notes). Ties break deterministically on
    ``(score, pitch, velocity, duration)``.
    """
    if len(candidates) < 2:
        return 0
    p_min = min(c[0] for c in candidates)
    p_max = max(c[0] for c in candidates)
    max_vel = max(c[1] for c in candidates)
    max_dur = max(c[2] for c in candidates)

    def _score(idx: int) -> tuple[float, int, int, float]:
        pitch, velocity, duration = candidates[idx]
        pitch_norm = (pitch - p_min) / (p_max - p_min) if p_max > p_min else 1.0
        vel_norm = velocity / max_vel if max_vel > 0 else 0.0
        dur_norm = duration / max_dur if max_dur > 0 else 0.0
        if prev_pitch is None:
            continuity = 0.0
        else:
            interval = abs(pitch - prev_pitch)
            continuity = 1.0 if interval <= 7 else (0.5 if interval <= 11 else 0.0)
        value = (
            _LEAD_WEIGHT_PITCH * pitch_norm
            + _LEAD_WEIGHT_VELOCITY * vel_norm
            + _LEAD_WEIGHT_DURATION * dur_norm
            + _LEAD_WEIGHT_CONTINUITY * continuity
        )
        # Overtone penalty: a weak AND brief +12/+19/+24 spike above a
        # stronger AND longer lower candidate is a leaked overtone.
        for j, (other_pitch, other_vel, other_dur) in enumerate(candidates):
            if j == idx:
                continue
            if (
                pitch - other_pitch in _OVERTONE_INTERVALS
                and other_vel > velocity
                and other_dur > duration
            ):
                value *= _LEAD_OVERTONE_PENALTY
                break
        return value, pitch, velocity, duration

    return max(range(len(candidates)), key=_score)


def _quantize_events(
    notes: list[_RawNote],
    bpm: int,
    grid: int,
    offset_s: float,
    instrument: str,
    mode: str,
    warnings: list[str],
) -> list[_Event]:
    """Snap note onsets/ends to the grid and merge simultaneous notes.

    Guitar mode keeps per-note ends so sustained notes can continue as ties
    across later onsets. Piano mode (whose output must stay a clean
    single-note line without tie walls) clips each note at the next onset
    (ties are fretted-only in this dialect, and re-articulating held chords
    at every onset would clutter the score). Lead-melody mode clips later,
    in ``_clip_notes_at_next_onset`` -- after ``_enforce_single_note``, so
    the slot competition can still compare real pre-clip durations.
    """
    seconds_per_unit = 60.0 / (bpm * grid)
    chords: dict[int, dict[int, tuple[int, int]]] = {}
    for note in notes:
        start_u = max(0, int(round((note.start - offset_s) / seconds_per_unit)))
        end_u = max(0, int(round((note.end - offset_s) / seconds_per_unit)))
        if end_u <= start_u:
            end_u = start_u + 1
        entry = chords.setdefault(start_u, {})
        prev_end, prev_vel = entry.get(note.pitch, (0, 0))
        entry[note.pitch] = (max(prev_end, end_u), max(prev_vel, note.velocity))

    events = [
        _Event(
            start=start_u,
            notes=tuple(
                _QNote(pitch=p, end=e, velocity=v)
                for p, (e, v) in sorted(ends.items())
            ),
        )
        for start_u, ends in sorted(chords.items())
    ]

    if instrument == "piano" and mode != "lead":
        _clip_notes_at_next_onset(events, warnings)
    return events


def _clip_notes_at_next_onset(events: list[_Event], warnings: list[str]) -> None:
    """Clip each note at the next event's onset (piano and lead modes).

    The output must stay a clean single-note line without tie walls (ties
    are fretted-only in this dialect, and re-articulating held notes at
    every onset would clutter the score). For lead mode this runs AFTER
    ``_enforce_single_note`` so the slot competition sees real pre-clip
    durations: clipping first would set every overlapping note's end to the
    next onset and turn the duration weight and the overtone-penalty
    duration check into no-ops.
    """
    clipped = 0
    for i, ev in enumerate(events[:-1]):
        next_start = events[i + 1].start
        for n in ev.notes:
            if n.end > next_start:
                n.end = max(next_start, ev.start + 1)
                clipped += 1
    if clipped:
        warnings.append(f"Clipped {clipped} notes overlapping the next note onset.")


def _clamp_pitches_to_guitar(
    events: list[_Event], warnings: list[str], drop_high: bool = False
) -> None:
    """Octave-shift bass notes up; fold or drop out-of-range high notes.

    Bass notes below ``MIN_GUITAR_PITCH`` are always octave-shifted up (a
    real fundamental just below the guitar range is worth preserving). For
    notes above ``MAX_GUITAR_PITCH``:

    * ``drop_high=False`` (clean MIDI uploads): octave-shift down, the
      historical behavior -- intentionally high notes in a clean MIDI file
      are real and worth keeping.
    * ``drop_high=True`` (audio transcription): drop them with a warning.
      On real guitar audio, pitches above MIDI 86 (fret 22) are almost
      always +12/+19/+24 overtone artifacts, and octave-shifting them down
      would inject wrong pitches into the score.

    Events whose notes are all dropped are removed entirely.
    """
    shifted = 0
    dropped_high = 0
    for ev in events:
        kept: list[_QNote] = []
        for n in ev.notes:
            while n.pitch < MIN_GUITAR_PITCH:
                n.pitch += 12
                shifted += 1
            if n.pitch > MAX_GUITAR_PITCH:
                if drop_high:
                    dropped_high += 1
                    continue
                while n.pitch > MAX_GUITAR_PITCH:
                    n.pitch -= 12
                    shifted += 1
            kept.append(n)
        ev.notes = tuple(kept)
    events[:] = [ev for ev in events if ev.notes]
    if shifted:
        warnings.append(
            f"Shifted {shifted} notes by octaves to fit the guitar range "
            f"(MIDI {MIN_GUITAR_PITCH}-{MAX_GUITAR_PITCH})."
        )
    if dropped_high:
        warnings.append(
            f"Dropped {dropped_high} notes above the guitar range "
            f"(MIDI >{MAX_GUITAR_PITCH}) as likely overtone artifacts "
            "instead of octave-folding them down."
        )


def _enforce_single_note(events: list[_Event], warnings: list[str]) -> None:
    """Keep only one note per grid slot in lead mode (weighted scoring).

    Quantization can snap two nearby melody onsets -- or a lead-cluster
    survivor plus a decaying accompaniment note -- onto the same grid
    unit. Keeping exactly one note, chosen with the same weighted melody
    scorer as ``_extract_lead_melody`` (with continuity relative to the
    previously kept melody pitch), guarantees the lead output stays a
    clean single-note line: no chords, no duplicate pitches, no fret-span
    warnings. Runs after octave clamping (and high-overtone dropping) so
    the surviving note is the final sounding pitch, and before lead-mode
    onset clipping so each candidate's duration is its real quantized
    (pre-clip) duration.
    """
    dropped = 0
    prev_pitch: int | None = None
    for ev in events:
        if len(ev.notes) > 1:
            dropped += len(ev.notes) - 1
            idx = _pick_lead_candidate(
                [
                    (n.pitch, n.velocity, max(0, n.end - ev.start))
                    for n in ev.notes
                ],
                prev_pitch,
            )
            ev.notes = (ev.notes[idx],)
        if ev.notes:
            prev_pitch = ev.notes[0].pitch
    events[:] = [ev for ev in events if ev.notes]
    if dropped:
        warnings.append(
            f"Lead mode: dropped {dropped} extra notes that quantized onto "
            "the same grid slot (weighted melody scoring: pitch, velocity, "
            "duration, and stepwise continuity)."
        )


def _dedupe_event_pitches(events: list[_Event], warnings: list[str]) -> None:
    """Drop pitches that collapsed onto each other after octave clamping.

    Two different source pitches an octave apart can clamp to the same
    value; keeping both would render two notes on the same string.
    """
    dropped = 0
    for ev in events:
        best: dict[int, _QNote] = {}
        for n in ev.notes:
            cur = best.get(n.pitch)
            if cur is None or (n.velocity, n.end) > (cur.velocity, cur.end):
                best[n.pitch] = n
        if len(best) != len(ev.notes):
            dropped += len(ev.notes) - len(best)
            ev.notes = tuple(best[p] for p in sorted(best))
    if dropped:
        warnings.append(f"Dropped {dropped} duplicate pitches (identical after octave clamping).")


def _select_voices(events: list[_Event], max_voices: int, warnings: list[str]) -> None:
    """Cap each beat at ``max_voices`` notes (bass + melody + strongest first)."""
    limit = max(1, min(int(max_voices), 6))
    dropped = 0
    for ev in events:
        if len(ev.notes) <= limit:
            continue
        lowest = min(ev.notes, key=lambda n: n.pitch)
        highest = max(ev.notes, key=lambda n: n.pitch)
        keep_ids = {id(lowest), id(highest)}
        for n in sorted(
            (n for n in ev.notes if id(n) not in keep_ids),
            key=lambda n: -n.velocity,
        ):
            if len(keep_ids) >= limit:
                break
            keep_ids.add(id(n))
        new_notes = tuple(n for n in ev.notes if id(n) in keep_ids)
        dropped += len(ev.notes) - len(new_notes)
        ev.notes = new_notes
    if dropped:
        warnings.append(
            f"Reduced {dropped} chord voices to at most {limit} per beat "
            "(kept bass, melody, and strongest notes)."
        )


def _estimate_frets(pitches: tuple[int, ...]) -> dict[int, tuple[int, int]]:
    """First-position fingering estimate without warning side effects."""
    scratch: list[str] = []
    return _first_position_mapping(pitches, scratch)


def _fret_span(mapping: dict[int, tuple[int, int]]) -> int:
    """Fret spread of the fretted notes only; open strings are excluded."""
    frets = [fret for (_string, fret) in mapping.values() if fret > 0]
    if len(frets) < 2:
        return 0
    return max(frets) - min(frets)


def _prune_wide_chords(events: list[_Event], max_span: int, warnings: list[str]) -> None:
    """Prune inner chord voices until the fretted-note span fits one hand.

    Open strings (fret 0) are excluded from the span so voicings like
    ``(0.6 10.1)`` are not falsely pruned. The lowest bass and highest
    melody notes always survive; if they alone exceed the span the chord is
    kept and reported via a warning.
    """
    dropped = 0
    wide_kept = 0
    for ev in events:
        while len(ev.notes) > 2:
            mapping = _estimate_frets(tuple(n.pitch for n in ev.notes))
            if _fret_span(mapping) <= max_span:
                break
            lowest = min(ev.notes, key=lambda n: n.pitch)
            highest = max(ev.notes, key=lambda n: n.pitch)
            middle = [n for n in ev.notes if n is not lowest and n is not highest]
            victim = min(middle, key=lambda n: (n.velocity, n.pitch))
            ev.notes = tuple(n for n in ev.notes if n is not victim)
            dropped += 1
        mapping = _estimate_frets(tuple(n.pitch for n in ev.notes))
        if _fret_span(mapping) > max_span:
            wide_kept += 1
    if dropped:
        warnings.append(
            f"Dropped {dropped} inner chord voices to keep fret spans within "
            f"{max_span} frets (open strings excluded from the span)."
        )
    if wide_kept:
        warnings.append(
            f"Kept {wide_kept} chords with wider fret spans (bass/melody priority)."
        )


def _first_position_mapping(
    pitches: tuple[int, ...], warnings: list[str]
) -> dict[int, tuple[int, int]]:
    """Deterministic fret-distance fallback: lowest playable fret per pitch.

    Strings are tried thin (1) to thick (6); the candidate with the lowest
    fret wins (ties resolve to the higher string). Pitches that cannot be
    placed on a free string fall back to any string; truly unplaceable
    pitches are dropped with a warning.
    """
    mapping: dict[int, tuple[int, int]] = {}
    used: set[int] = set()
    for p in sorted(pitches, reverse=True):
        candidates = [
            (p - GUITAR_OPEN_STRINGS[s], s)
            for s in range(1, 7)
            if s not in used and 0 <= p - GUITAR_OPEN_STRINGS[s] <= MAX_FRET
        ]
        if not candidates:
            candidates = [
                (p - GUITAR_OPEN_STRINGS[s], s)
                for s in range(1, 7)
                if 0 <= p - GUITAR_OPEN_STRINGS[s] <= MAX_FRET
            ]
        if not candidates:
            warnings.append(f"Note {p} cannot be played on a 6-string guitar and was dropped.")
            continue
        fret, string = min(candidates)
        used.add(string)
        mapping[p] = (string, fret)
    return mapping


def _free_fingering(
    pitch: int,
    occupied: set[int],
    base_fret: int | None = None,
    max_fret: int = _FREE_FINGERING_MAX_FRET,
    max_fret_jump: int = _MAX_FRET_JUMP,
) -> tuple[int, int] | None:
    """Lowest-fret ``fret.string`` position for ``pitch`` on a free string.

    Used when re-fingering a newly struck note purely to preserve a decaying
    held note's tie. Candidates must satisfy both guards:

    * ``fret <= max_fret`` (default 12) -- without this cap, a decaying held
      note occupying strings 1-3 could push the new note onto a thick string
      at frets 16-21;
    * when the note's natural/preferred fret (``base_fret``) is known,
      ``fret <= base_fret + max_fret_jump`` (default 5) -- re-fingering a
      first-position note a dozen frets up just to keep a decaying tie
      ringing is musically absurd.

    When no acceptable low-position placement exists, ``None`` is returned so
    the caller terminates the held tie instead (a clean re-strike, like a
    real guitarist would play it).
    """
    candidates = [
        (pitch - GUITAR_OPEN_STRINGS[s], s)
        for s in range(1, 7)
        if s not in occupied and 0 <= pitch - GUITAR_OPEN_STRINGS[s] <= max_fret
    ]
    if base_fret is not None:
        candidates = [
            (fret, s) for fret, s in candidates if fret <= base_fret + max_fret_jump
        ]
    if not candidates:
        return None
    fret, string = min(candidates)
    return string, fret


def _tuttut_fingerings(
    events: list[_Event], bpm: int, grid: int
) -> tuple[dict[int, dict[int, tuple[int, int]]] | None, str | None]:
    """Map event pitches to ``{pitch: (alphaTex string, fret)}`` via tuttut.

    Builds a scratch PrettyMIDI holding exactly the quantized events, runs
    tuttut's Viterbi fingering optimization, and aligns its chord sequence
    with our events. The tuning is built with ``nfrets=MAX_FRET`` so the
    fretboard covers the exact playable range (MIDI 40-86) enforced by
    ``_clamp_pitches_to_guitar``; tuttut's default ``Tuning()`` only spans
    20 frets (MIDI 40-84), which makes its internal out-of-bounds fix
    octave-fold pitches 85/86 and breaks the event alignment.

    Returns ``(fingerings, None)`` on full success; ``(fingerings,
    reason)`` when only some events could not be aligned (tuttut re-voiced
    them; their absence from the returned dict makes the caller fall back
    per-event to the deterministic fret-distance fingering, which preserves
    the exact event pitches and enforces unique strings, at most 6 per
    event); or ``(None, reason)`` when tuttut cannot be imported, crashes,
    or returns a mismatched event count -- in that case the whole score
    falls back. The reason is reported to the caller instead of being
    silently swallowed. Never raises.
    """
    try:
        from pretty_midi import note_name_to_number
        from tuttut.logic.tab import Tab
        from tuttut.logic.theory import Tuning
    except Exception as exc:
        return None, f"tuttut could not be imported ({exc!r})"

    seconds_per_unit = 60.0 / (bpm * grid)
    scratch = pretty_midi.PrettyMIDI(resolution=480, initial_tempo=bpm)
    instrument = pretty_midi.Instrument(program=GUITAR_PROGRAM)
    for ev in events:
        for n in ev.notes:
            instrument.notes.append(
                pretty_midi.Note(
                    velocity=100,
                    pitch=int(n.pitch),
                    start=ev.start * seconds_per_unit,
                    end=n.end * seconds_per_unit,
                )
            )
    scratch.instruments.append(instrument)

    try:
        tab = Tab("score_ai_scratch", Tuning(nfrets=MAX_FRET), scratch)
        chords = []
        for measure in tab.tab["measures"]:
            for event in measure["events"]:
                if "notes" in event:
                    chords.append(event["notes"])
    except Exception as exc:
        return None, f"tuttut fingering optimization failed ({exc!r})"

    if len(chords) != len(events):
        return None, (
            f"tuttut produced {len(chords)} note events for {len(events)} "
            "quantized events, so the results could not be aligned"
        )

    result: dict[int, dict[int, tuple[int, int]]] = {}
    mismatches = 0
    for ev, notes in zip(events, chords):
        entry: dict[int, tuple[int, int]] = {}
        try:
            for n in notes:
                pitch = int(note_name_to_number(f"{n['degree']}{n['octave']}"))
                # tuttut string index 0 = thinnest string = alphaTex string 1.
                entry[pitch] = (int(n["string"]) + 1, int(n["fret"]))
        except Exception as exc:
            return None, f"tuttut returned an unreadable fingering ({exc!r})"
        if set(entry) != {n.pitch for n in ev.notes}:
            # tuttut re-voiced this event (its fretboard tuning does not
            # cover every pitch). A tiny fraction of mismatches must not
            # discard the optimization for the whole score: keep the
            # aligned events and let the caller fall back per-event to the
            # deterministic fret-distance fingering (exact event pitches,
            # unique strings, at most 6 per event) for the re-voiced ones.
            mismatches += 1
            continue
        result[ev.start] = entry
    if mismatches:
        return result, (
            f"tuttut re-voiced {mismatches} of {len(events)} events "
            "(its fretboard tuning does not cover every pitch); those "
            "events use the deterministic fret-distance fallback"
        )
    return result, None


def _split_dotted(total: int, cap: int) -> list[tuple[int, int]]:
    """Decompose ``total`` units into ``(base, dots)`` duration parts.

    Each part covers ``_dot_units(base, dots)`` grid units (powers of two,
    dotted, or double-dotted), so e.g. 3 units become a single dotted
    eighth instead of ``.8 + .16`` tied pairs. ``base`` never exceeds
    ``cap`` (a whole note).
    """
    parts: list[tuple[int, int]] = []
    remaining = total
    while remaining > 0:
        power = 1 << (remaining.bit_length() - 1)
        if power > cap:
            power = cap
        if remaining * 2 == power * 3:  # remaining == 1.5 * power
            parts.append((power, 1))
            remaining = 0
        elif remaining * 4 == power * 7:  # remaining == 1.75 * power
            parts.append((power, 2))
            remaining = 0
        else:
            parts.append((power, 0))
            remaining -= power
    return parts


def _dot_units(base: int, dots: int) -> int:
    """Grid units actually covered by a ``(base, dots)`` duration part."""
    if dots == 1:
        return base * 3 // 2
    if dots == 2:
        return base * 7 // 4
    return base


def _continuation(
    content: tuple[_SegmentNote, ...], instrument: str
) -> tuple[_SegmentNote, ...]:
    """Content for pieces after the first of a sustained interval.

    Guitar mode turns every note into a tie; piano mode re-articulates.
    """
    if instrument == "guitar":
        return tuple(
            _SegmentNote(
                pitch=c.pitch, string=c.string, fret=c.fret,
                tie=True, velocity=c.velocity,
            )
            for c in content
        )
    return content


def _build_segments(
    events: list[_Event],
    fingerings: dict[int, dict[int, tuple[int, int]]],
    measure_units: int,
    max_units: int,
    instrument: str,
    warnings: list[str],
) -> list[_Segment]:
    """Slice quantized notes into measure-safe beats with ties and dots.

    Guitar mode keeps sustained notes sounding across later onsets: at every
    change point (a note start or end) a still-sounding note is re-emitted
    as a tie (``-.string``) inside the new chord instead of being re-struck.
    A newly struck note never shares a string with a held note: it prefers
    its own fingering when the string is free, is re-fingered onto another
    free string when occupied, and only when no string is free does the
    held note's tie get terminated (like a real re-strike on guitar).
    """
    if not events:
        return []

    events_by_start = {ev.start: ev for ev in events}
    change_points = sorted(
        {ev.start for ev in events} | {n.end for ev in events for n in ev.notes}
    )

    segments: list[_Segment] = []
    active: dict[int, _ActiveSpan] = {}
    reassignments = 0
    terminations = 0
    fret_cap_terminations = 0

    for t, next_t in zip(change_points, change_points[1:]):
        # Retire spans that stopped sounding at or before t.
        for span in [s for s in active.values() if s.end <= t]:
            active.pop(span.string, None)

        ev = events_by_start.get(t)
        if ev is not None:
            for note in sorted(ev.notes, key=lambda n: (-n.velocity, -n.pitch)):
                # A same-pitch note still sounding is re-struck: stop the old one.
                for span in [s for s in active.values() if s.pitch == note.pitch]:
                    active.pop(span.string, None)
                    terminations += 1
                occupied = set(active)
                base = fingerings.get(t, {}).get(note.pitch)
                string = fret = None
                if base is not None and base[0] not in occupied:
                    string, fret = base
                else:
                    base_fret = base[1] if base is not None else None
                    alternative = _free_fingering(note.pitch, occupied, base_fret)
                    if alternative is not None:
                        string, fret = alternative
                        reassignments += 1
                    elif base is not None:
                        # No acceptable low-position free string (fret cap or
                        # jump guard rejected every placement): re-strike ends
                        # the held note's tie. If a placement only existed
                        # outside the guards, the termination was forced by
                        # them rather than by the pitch being unplaceable.
                        victim = active.pop(base[0], None)
                        if victim is not None:
                            victim.end = t
                            terminations += 1
                        if _free_fingering(
                            note.pitch,
                            occupied,
                            base_fret,
                            max_fret=MAX_FRET,
                            max_fret_jump=MAX_FRET,
                        ) is not None:
                            fret_cap_terminations += 1
                        string, fret = base
                    else:
                        continue  # unplaceable pitch (already warned about)
                active[string] = _ActiveSpan(
                    pitch=note.pitch, start=t, end=note.end,
                    velocity=note.velocity, string=string, fret=fret,
                )

        content = tuple(
            _SegmentNote(
                pitch=span.pitch, string=span.string, fret=span.fret,
                tie=span.start < t, velocity=span.velocity,
            )
            for span in (active[key] for key in sorted(active))
        )
        if not content:
            continue  # gap between notes; rendered as rests later

        cursor = t
        first_piece = True
        while cursor < next_t:
            measure_end = (cursor // measure_units + 1) * measure_units
            piece_end = min(next_t, measure_end)
            for base, dots in _split_dotted(piece_end - cursor, max_units):
                covered = _dot_units(base, dots)
                piece_content = (
                    content if first_piece else _continuation(content, instrument)
                )
                segments.append(
                    _Segment(
                        start=cursor, units=covered, base=base, dots=dots,
                        content=piece_content,
                    )
                )
                cursor += covered
                first_piece = False

    if reassignments:
        warnings.append(
            f"Re-fingered {reassignments} notes onto free strings to avoid "
            "colliding with held notes."
        )
    if fret_cap_terminations:
        warnings.append(
            f"Terminated {fret_cap_terminations} held-note ties rather than "
            f"re-fingering new notes above fret {_FREE_FINGERING_MAX_FRET} or "
            f"more than {_MAX_FRET_JUMP} frets from their natural position."
        )
    if terminations:
        warnings.append(
            f"Terminated {terminations} held-note ties whose strings were "
            "needed by new notes."
        )
    return segments


def _enforce_unique_strings(
    segments: list[_Segment], instrument: str, warnings: list[str]
) -> None:
    """Final defensive check: at most one note per string per beat (guitar)."""
    if instrument != "guitar":
        return
    dropped = 0
    for seg in segments:
        best: dict[int, _SegmentNote] = {}
        for c in seg.content:
            cur = best.get(c.string)
            if cur is None or c.velocity > cur.velocity:
                best[c.string] = c
        if len(best) != len(seg.content):
            dropped += len(seg.content) - len(best)
            seg.content = tuple(best[s] for s in sorted(best))
    if dropped:
        warnings.append(f"Dropped {dropped} notes sharing a string within the same beat.")


def _build_measures(
    segments: list[_Segment], measure_units: int, grid: int, instrument: str
) -> list[str]:
    """Assemble the final measure strings (rests fill all gaps)."""
    max_units = 4 * grid  # whole note
    total_units = segments[-1].start + segments[-1].units if segments else 0
    n_measures = max(1, -(-total_units // measure_units))  # ceil division

    measures: list[str] = []
    seg_index = 0
    pos = 0
    for _m in range(n_measures):
        measure_end = (pos // measure_units + 1) * measure_units
        tokens: list[str] = []
        while pos < measure_end:
            if seg_index < len(segments) and segments[seg_index].start == pos:
                seg = segments[seg_index]
                seg_index += 1
                tokens.append(_render_segment(seg, grid, instrument))
                pos += seg.units
            else:
                next_start = (
                    segments[seg_index].start if seg_index < len(segments) else measure_end
                )
                gap_end = min(next_start, measure_end)
                for base, dots in _split_dotted(gap_end - pos, max_units):
                    tokens.append(f"r.{4 * grid // base}{_DOTS_SUFFIX[dots]}")
                    pos += _dot_units(base, dots)
        measures.append(" ".join(tokens))
    return measures


def _render_segment(segment: _Segment, grid: int, instrument: str) -> str:
    """Render one beat token (note, chord, tie, or rest, with dots)."""
    duration = 4 * grid // segment.base
    suffix = _DOTS_SUFFIX[segment.dots]
    if instrument == "piano":
        names = [_pitch_to_name(c.pitch) for c in segment.content]
        if not names:
            return f"r.{duration}{suffix}"
        if len(names) == 1:
            return f"{names[0]}.{duration}{suffix}"
        return "(" + " ".join(names) + f").{duration}{suffix}"

    content = segment.content
    if not content:
        return f"r.{duration}{suffix}"
    if len(content) == 1:
        c = content[0]
        if c.tie:
            return f"-.{c.string}.{duration}{suffix}"
        return f"{c.fret}.{c.string}.{duration}{suffix}"
    inner = " ".join(
        f"-.{c.string}" if c.tie else f"{c.fret}.{c.string}" for c in content
    )
    return f"({inner}).{duration}{suffix}"


def _pitch_to_name(pitch: int) -> str:
    """Scientific pitch name (C4 == MIDI 60) as accepted by alphaTab."""
    return f"{PITCH_NAMES[pitch % 12]}{pitch // 12 - 1}"


def _escape_title(title: str) -> str:
    return title.replace('"', "'").replace("\\", "")

