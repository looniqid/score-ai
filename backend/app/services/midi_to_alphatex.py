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
   folded. Short/degenerate inputs fall back to the MIDI tempo map. When the
   audio path supplies ``beat_times`` (librosa beat tracking on the WAV),
   quantization instead snaps onto that DYNAMIC beat-synchronous grid,
   reconciled with the manual/estimated tempo (subdivided / kept / thinned
   at ~0.5x/1x/2x, or folded into the preferred range when no manual BPM
   exists); the ``\\tempo`` header keeps the exact manual BPM whenever it
   reconciles. Notes before the first audio beat shift the whole grid
   forward by whole beats instead of being clamped onto beat 1.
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
   notes crossing barlines split with ties. On the audio path the number of
   simultaneously carried-over ties per beat -- including beats that start
   at a barline -- is capped (bass, highest, and most recent survive) so
   long ``basic-pitch`` sustains cannot hog strings 1-5 and force new notes
   onto absurd frets, and adjacent identical pure-tie beats coalesce into
   one longer tie beat when the combined duration is representable.
7. Guitar fingering: ``fret.string`` positions via ``tuttut`` (Viterbi) when
   available, with a deterministic first-position fallback. Newly struck
   notes never share a string with a held (tied) note: they are re-fingered
   onto a free string, or the held note's tie is terminated first. On the
   audio path a post-fingering playability guard validates tuttut's ACTUAL
   assigned frets (no fret above the ``max_fret_audio`` ceiling, no
   non-open span beyond ``max_chord_fret_span``, no note parked far above
   its lowest available position); violating events fall back per-event to
   the first-position mapping. Held-note collision re-fingering follows the
   same jump/span limits on the audio path: rather than re-fingering a new
   note onto a string that would jump more than 4 frets above its natural
   position or break the beat's non-open span, the blocking tie is
   terminated and the note keeps its natural position.
8. Emit alphaTex in the exact dialect enforced by ``alphatex_validator.py``.

The alphaTex string is the single source of truth for the frontend
(AGENTS.md constraint 3); raw ``.mid`` data is never sent to alphaTab.
"""

from __future__ import annotations

import bisect
import math
import statistics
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
# Supported tempo bounds (v3.1: shared with the API layer's request
# validation so /api/notes-to-* and the converter can never disagree).
MIN_BPM = 20
MAX_BPM = 400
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
# Audio beat-synchronous quantization (Step 3.6): relative tolerance around
# the 0.5x / 1x / 2x relations when deciding whether the manual BPM and the
# detected audio tempo describe the same pulse (possibly a tempo "octave"
# apart).
_RECONCILE_TOLERANCE = 0.20
# A usable dynamic grid needs at least this many beats...
_MIN_DYNAMIC_BEATS = 4
# ... and must span at least this many seconds (roughly 3 s of audio at
# moderate tempi, minus the head/tail beats the tracker does not lock onto).
_MIN_DYNAMIC_SPAN_S = 2.0
# After half-time thinning the beat mapper still needs at least one
# interval to interpolate over.
_MIN_ACTIVE_BEATS = 2
# Post-fingering playability guard (audio path): tuttut sometimes parks a
# hand at frets 5-10 (or even 21) even though a much lower position exists
# -- e.g. "(0.1 0.2 21.3 21.5)" where every MIDI pitch passed the
# MAX_GUITAR_FRET_AUDIO ceiling but the CHOSEN frets did not (21.3 = E5 =
# MIDI 76, 21.5 = F#4 = MIDI 66). A note is "stuck" when its assigned fret
# is more than this many frets above the lowest fret the pitch can take on
# ANY string (ignoring same-chord occupations, because rejection re-voices
# the whole event via the deterministic first-position fallback).
_TUTTUT_FRET_JUMP_MAX = 4
# Compact-grip exemption for the stuck-hand rule above: a chord whose
# non-open fret span is at most this wide AND that contains at least one
# note anchored within 1 fret of its own lowest available position is a
# valid grip up the neck (the anchored note's minimum forces that hand
# position), not a stuck hand. Without this, (9.1 7.4) (C#5 + A3) was
# rejected and the first-position fallback produced the impossible
# (9.1 2.3) 7-fret stretch.
_COMPACT_GRIP_SPAN = 3
# Tie decluttering (audio path): maximum simultaneously carried-over (tied)
# strings per beat. Long basic-pitch sustains otherwise hog strings 1-5 for
# dozens of beats, emitting unreadable walls of "(-.2 -.3 -.4 -.5 -.6).8"
# pure-tie chords and forcing newly struck notes onto absurd frets.
_MAX_CARRIED_TIES = 3


@dataclass
class TranscribedNote:
    """A cleaned, pre-quantization note extracted from the source MIDI.

    The v3.1 piano-roll cutpoint: ``convert_midi_to_alphatex`` records the
    note list exactly as it enters tempo estimation and quantization (after
    the denoising stages, before any grid snapping), so the frontend editor
    and ``POST /api/notes-to-alphatex`` round-trip the same objects without
    re-filtering them.
    """

    start_s: float
    end_s: float
    pitch: int
    velocity: int


@dataclass
class ConversionResult:
    """Result of a MIDI -> alphaTex conversion.

    ``notes`` (v3.1) is the post-filter / pre-quantization note list captured
    at the piano-roll cutpoint, and ``duration_s`` is the latest note end in
    seconds (0.0 when there are no notes).
    """

    alphatex: str
    warnings: list[str] = field(default_factory=list)
    bpm: int = DEFAULT_BPM
    notes: list[TranscribedNote] = field(default_factory=list)
    duration_s: float = 0.0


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
    beat_times: list[float] | None = None,
    skip_cleanup: bool = False,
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
            instead of octave-folded wrong pitches), AND tuttut's actual
            assigned frets are post-checked (no fret above the ceiling, no
            non-open span beyond ``max_chord_fret_span``, no note far above
            its lowest available position) with a per-event first-position
            fallback for violations. ``None`` (clean MIDI
            uploads) keeps the full 0-22 fret range with octave folding and
            skips the post-fingering guard.
        drop_high_out_of_range: Drop notes above the guitar range (MIDI
            40-86) instead of octave-folding them down. Use on the audio
            transcription path, where pitches above MIDI 86 are almost
            always overtone artifacts; clean MIDI uploads keep octave
            folding.
        beat_times: Optional audio beat times in seconds (the audio
            transcription path extracts them from the WAV via librosa; the
            direct MIDI upload path never passes them). When supplied,
            quantization snaps notes onto this DYNAMIC beat-synchronous
            grid instead of the fixed grid: the grid is reconciled with
            ``bpm`` -- subdivided, kept, or thinned at ~0.5x/1x/2x within
            ±20%, or folded into the preferred range when ``bpm`` is None --
            and the ``\\tempo`` header uses the exact manual ``bpm``
            whenever it reconciles (the rounded median BPM of the active
            grid otherwise). Degenerate or unreconcilable grids fall back
            to the fixed grid with a warning.
        skip_cleanup: Skip every destructive pre-quantization denoising
            stage (ghost-note duration filter, weak-velocity filter,
            same-pitch fragment merge, audio fret ceiling, overtone
            suppression, and lead-melody extraction) and treat the input
            notes as the source of truth. Used by the v3.1 piano-roll
            re-entry path (``POST /api/notes-to-alphatex``) so manually
            edited notes -- including quiet or very short hand-added ones --
            are never silently re-filtered. Tempo estimation, quantization,
            guitar pitch clamping, chord sanity, fret-aware alignment, and
            validation still run.

    Returns:
        A ``ConversionResult`` with the alphaTex source, human readable
        warnings, the resolved BPM, and (v3.1) the post-filter /
        pre-quantization note list plus its total duration in seconds.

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
    if skip_cleanup:
        # v3.1 piano-roll re-entry (POST /api/notes-to-alphatex): the edited
        # notes are the source of truth, so every destructive
        # pre-quantization filter is bypassed -- ghost duration, weak
        # velocity, same-pitch fragment merge, the audio fret ceiling,
        # overtone suppression, and lead-melody extraction. A user-added
        # quiet/short note must survive verbatim (no silent double
        # filtering); tempo estimation, quantization, clamping, chord
        # sanity, fret-aware alignment, and validation all still run.
        merged_notes = notes
    else:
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
                warnings.append(
                    f"Removed {weak_count} notes with velocity below {min_note_velocity}."
                )
            kept_notes = strong_notes
        merged_notes = _merge_same_pitch_notes(kept_notes, same_pitch_merge_gap_s)
        merge_count = len(kept_notes) - len(merged_notes)
        if merge_count > 0:
            warnings.append(
                f"Merged {merge_count} same-pitch note fragments with gaps "
                f"under {same_pitch_merge_gap_s}s."
            )

        # --- audio-path upper fret ceiling (MAX_GUITAR_FRET_AUDIO) ----------
        if max_fret_audio is not None and instrument == "guitar":
            merged_notes = _drop_above_audio_fret_ceiling(
                merged_notes, max_fret_audio, warnings
            )

        # --- harmonic overtone suppression (pre-quantization, Step 3.4) -----
        if overtone_filter_enabled:
            merged_notes = _suppress_overtones(
                merged_notes,
                overtone_onset_window_s,
                overtone_velocity_ratio,
                overtone_sustain_velocity_ratio,
                warnings,
            )

        # --- lead melody extraction (Step 3.4) ------------------------------
        if mode == "lead":
            merged_notes = _extract_lead_melody(
                merged_notes, warnings, lead_cluster_window_s
            )

    # --- tempo --------------------------------------------------------------
    # Beat-synchronous quantization (Step 3.6): when real ``beat_times`` are
    # supplied they are reconciled against the manual/estimated tempo into
    # the ACTIVE grid used for quantization; the \tempo header follows the
    # exact manual BPM whenever it reconciles (0.5x/1x/2x within ±20%),
    # otherwise the active grid's rounded median BPM.
    dynamic_beats: list[float] | None = None
    if beat_times is not None:
        dynamic_beats, dynamic_bpm, beat_note = _reconcile_beats(
            beat_times, bpm, bpm_preferred_min, bpm_preferred_max
        )
        if beat_note:
            warnings.append(beat_note)

    if dynamic_beats is not None:
        # dynamic_bpm is not None whenever dynamic_beats is not None
        # (invariant of _reconcile_beats).
        resolved_bpm = int(dynamic_bpm)
        offset_s = 0.0  # phase comes from the beat mapper, not an offset
    elif bpm is not None:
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
    if not MIN_BPM <= resolved_bpm <= MAX_BPM:
        raise ValueError(
            f"bpm {resolved_bpm} is outside the supported range "
            f"{MIN_BPM}-{MAX_BPM}"
        )

    # --- quantization + guitar chord sanity ---------------------------------
    events = _quantize_events(
        merged_notes,
        resolved_bpm,
        grid,
        offset_s,
        instrument,
        mode,
        warnings,
        beat_times=dynamic_beats,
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
                events,
                resolved_bpm,
                grid,
                max_fret_audio=max_fret_audio,
                max_span=max_chord_fret_span,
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
    # Tie decluttering (Step 3.7) is audio-path only (drop_high_out_of_range
    # marks the basic-pitch path): direct .mid uploads keep the historical
    # unlimited-tie behavior byte-for-byte. The stricter collision
    # re-fingering (terminate instead of an out-of-guard re-fingering) is
    # gated on the audio fret ceiling being set, like the post-fingering
    # guard.
    segments = _build_segments(
        events,
        fingerings,
        measure_units,
        max_units,
        instrument,
        warnings,
        max_carried_ties=(
            _MAX_CARRIED_TIES
            if (drop_high_out_of_range and instrument == "guitar")
            else None
        ),
        refinger_limits=(
            (_TUTTUT_FRET_JUMP_MAX, max_chord_fret_span)
            if (max_fret_audio is not None and instrument == "guitar")
            else None
        ),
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
    return ConversionResult(
        alphatex=f"{header}\n{body}",
        warnings=warnings,
        bpm=resolved_bpm,
        # v3.1 piano-roll cutpoint: the note list exactly as it entered
        # tempo estimation / quantization (pre-quantization, in seconds).
        notes=[
            TranscribedNote(
                start_s=n.start, end_s=n.end, pitch=n.pitch, velocity=n.velocity
            )
            for n in merged_notes
        ],
        duration_s=max((n.end for n in merged_notes), default=0.0),
    )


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


# --- Step 3.6: audio beat-synchronous quantization ----------------------------
#
# When the audio path extracts real beat times (transcriber._extract_beat_times
# via librosa onset_strength + beat_track), quantization snaps note
# onsets/ends onto that DYNAMIC grid instead of a fixed seconds-per-unit
# grid, so rubato drift disappears. The detected grid is first reconciled
# with the tempo the user asked for (see _reconcile_beats).


def _sanitize_beat_times(times: object) -> list[float] | None:
    """Validate/clean raw beat times into a usable, strictly increasing grid.

    Accepts any iterable of seconds (lists, tuples, numpy arrays): non-finite
    and negative values are dropped, any beat that does not strictly increase
    the sequence is discarded, and the result must contain at least
    ``_MIN_DYNAMIC_BEATS`` beats spanning at least ``_MIN_DYNAMIC_SPAN_S``
    seconds (roughly 3 s of audio at moderate tempi). Returns ``None`` when
    the grid is unusable -- never raises.
    """
    if times is None:
        return None
    try:
        iterator = iter(times)
    except TypeError:
        return None
    clean: list[float] = []
    for value in iterator:
        try:
            t = float(value)
        except (TypeError, ValueError):
            continue
        if not math.isfinite(t) or t < 0.0:
            continue
        if clean and t <= clean[-1]:
            continue
        clean.append(t)
    if len(clean) < _MIN_DYNAMIC_BEATS or clean[-1] - clean[0] < _MIN_DYNAMIC_SPAN_S:
        return None
    return clean


def _median_period(beats: list[float]) -> float:
    """Median inter-beat interval in seconds (beats strictly increase)."""
    return float(statistics.median([b - a for a, b in zip(beats, beats[1:])]))


def _thin_beats(beats: list[float], parity: int = 0) -> list[float]:
    """Keep every other beat (half-time grid thinning).

    Used when the detected grid is twice as fast as the reconciled tempo
    (the tracker locked onto a double-speed pulse, or the user's BPM is half
    the detected one). ``parity=0`` (the default) keeps the FIRST detected
    beat as the phase anchor: librosa's first beat is where it locked the
    downbeat phase, so keeping it preserves the score's beat-1 alignment.
    """
    return beats[parity::2]


def _subdivide_beats(beats: list[float]) -> list[float]:
    """Insert midpoints between consecutive beats (double-time subdivision).

    Used when the detected grid is half as fast as the reconciled tempo; the
    interpolated midpoints give the quantizer the finer pulse the manual BPM
    implies while staying exactly on the detected phase.
    """
    out: list[float] = []
    for a, b in zip(beats, beats[1:]):
        out.append(a)
        out.append((a + b) / 2.0)
    out.append(beats[-1])
    return out


def _make_beat_mapper(beats: list[float]):
    """Build a piecewise-linear seconds -> beat-position mapper.

    Between two adjacent audio beats the position is interpolated linearly
    (audio beat ``k`` maps to position ``k``), so every detected beat lands
    on a whole beat of the score grid regardless of rubato. Outside the
    detected span BOTH ends extrapolate with the MEDIAN beat period: the
    first/last intervals are frequent outliers (pickup rush, final
    ritardando), and a positive median period also guarantees the mapper
    stays strictly increasing, so ``start`` and ``end`` positions can never
    invert under strong rubato.
    """
    median_period = _median_period(beats)

    def mapper(t: float) -> float:
        if t <= beats[0]:
            return (t - beats[0]) / median_period
        if t >= beats[-1]:
            return float(len(beats) - 1) + (t - beats[-1]) / median_period
        i = bisect.bisect_right(beats, t) - 1
        return i + (t - beats[i]) / (beats[i + 1] - beats[i])

    return mapper


def _reconcile_beats(
    beat_times: list[float] | None,
    manual_bpm: int | None,
    preferred_min: float,
    preferred_max: float,
) -> tuple[list[float] | None, int | None, str | None]:
    """Reconcile the detected audio beat grid with the requested tempo.

    Returns ``(active_beats, header_bpm, note)``: ``active_beats`` is the
    grid quantization should use (``None`` = fall back to the fixed grid),
    ``header_bpm`` the ``\\tempo`` value, and ``note`` a concise
    human-readable mode summary (``None`` when there is nothing to report).

    Reconciliation rules:

    * ``manual_bpm`` reconciles with the detected median tempo at ~1x, ~2x,
      or ~0.5x (within ±20%): the grid is kept / thinned / subdivided
      accordingly and stays dynamic, while the ``\\tempo`` header uses the
      EXACT manual BPM (the user's intent wins the header; the active grid
      median is reported alongside in the warning).
    * ``manual_bpm`` unrelated to the detected tempo: fixed grid at the
      manual BPM, with a warning.
    * no ``manual_bpm``: the detected grid is folded into the preferred BPM
      range (subdivide when too slow, thin when too fast) exactly like
      ``_fold_bpm`` folds a tempo estimate, and the header is the ROUNDED
      MEDIAN BPM of the active (folded) grid.
    * Degenerate grids (fewer than 4 beats, non-increasing, span under 2 s)
      or an active dynamic tempo outside 20-400 BPM fall back to the fixed
      grid.
    """
    beats = _sanitize_beat_times(beat_times)
    if beats is None:
        return None, None, (
            "Audio beat tracking produced an unusable beat grid (fewer than "
            f"{_MIN_DYNAMIC_BEATS} beats, non-increasing, or spanning under "
            f"{_MIN_DYNAMIC_SPAN_S:.0f} s); quantized on the fixed tempo grid."
        )
    detected_bpm = 60.0 / _median_period(beats)

    if manual_bpm is not None:
        ratio = detected_bpm / float(manual_bpm)
        target = None
        for candidate in (1.0, 2.0, 0.5):
            if abs(ratio / candidate - 1.0) <= _RECONCILE_TOLERANCE:
                target = candidate
                break
        if target is None:
            return None, None, (
                f"Detected audio tempo ~{detected_bpm:.0f} BPM is unrelated "
                f"to the manual {manual_bpm} BPM (not ~0.5x/1x/2x); "
                f"quantized on the fixed {manual_bpm} BPM grid instead."
            )
        if target == 2.0:
            active = _thin_beats(beats)
            prefix = (
                f"Detected audio tempo ~{detected_bpm:.0f} BPM is about "
                f"twice the manual {manual_bpm} BPM; thinned the dynamic "
                "beat-synchronous grid to every other beat"
            )
        elif target == 0.5:
            active = _subdivide_beats(beats)
            prefix = (
                f"Detected audio tempo ~{detected_bpm:.0f} BPM is about half "
                f"the manual {manual_bpm} BPM; subdivided the dynamic "
                "beat-synchronous grid at beat midpoints"
            )
        else:
            active = list(beats)
            prefix = (
                f"Manual BPM {manual_bpm} matched the detected audio tempo "
                f"(~{detected_bpm:.0f} BPM); kept the dynamic "
                "beat-synchronous grid"
            )
        if len(active) < _MIN_ACTIVE_BEATS:
            return None, None, (
                "Dynamic beat grid collapsed to fewer than "
                f"{_MIN_ACTIVE_BEATS} beats during reconciliation; "
                "quantized on the fixed tempo grid."
            )
        active_bpm = 60.0 / _median_period(active)
        if not 20 <= active_bpm <= 400:
            return None, None, (
                f"Dynamic grid tempo ~{active_bpm:.0f} BPM is outside the "
                "supported 20-400 range; quantized on the fixed tempo grid."
            )
        note = (
            f"{prefix} (active median ~{active_bpm:.0f} BPM) with the tempo "
            f"header at the manual {manual_bpm} BPM."
        )
        return active, int(manual_bpm), note

    # No manual BPM: fold the detected grid into the preferred BPM range
    # (subdivide when too slow, thin when too fast), like _fold_bpm.
    active = list(beats)
    folded_bpm = detected_bpm
    folded = False
    for _ in range(2):
        if folded_bpm < preferred_min:
            folded_bpm *= 2.0
            active = _subdivide_beats(active)
            folded = True
        elif folded_bpm > preferred_max:
            folded_bpm /= 2.0
            active = _thin_beats(active)
            folded = True
        else:
            break
    if len(active) < _MIN_ACTIVE_BEATS:
        return None, None, (
            "Dynamic beat grid collapsed to fewer than "
            f"{_MIN_ACTIVE_BEATS} beats during folding; quantized on the "
            "fixed tempo grid."
        )
    header_bpm = int(round(60.0 / _median_period(active)))
    if not 20 <= header_bpm <= 400:
        return None, None, (
            f"Dynamic grid tempo ~{header_bpm} BPM is outside the supported "
            "20-400 range; quantized on the fixed tempo grid."
        )
    note = (
        "Quantized on the dynamic audio beat-synchronous grid "
        f"(~{header_bpm} BPM median active grid tempo"
    )
    if folded:
        note += (
            f"; folded from ~{detected_bpm:.0f} BPM to stay within the "
            f"preferred {int(preferred_min)}-{int(preferred_max)} BPM range"
        )
    note += ")."
    return active, header_bpm, note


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
    beat_times: list[float] | None = None,
) -> list[_Event]:
    """Snap note onsets/ends to the grid and merge simultaneous notes.

    With ``beat_times`` (the reconciled audio beat grid), seconds are mapped
    through a piecewise-linear beat mapper instead of a fixed
    ``seconds_per_unit``: every audio beat maps to a whole beat of grid
    units, so rubato drift disappears. ``start`` and ``end`` go through the
    SAME mapper (and the same whole-beat shift), so all downstream
    durations -- including the pre-clip durations compared by
    ``_enforce_single_note`` in lead mode, which runs BEFORE
    ``_clip_notes_at_next_onset`` -- stay in one consistent unit system, and
    the strictly increasing mapper guarantees no start/end inversion under
    strong rubato (a note mapping to less than half a grid unit still gets
    the minimum audible duration of one unit).

    Notes before the first audio beat extrapolate to negative beat
    positions; instead of clamping them onto slot 0 (which would pile a
    whole pickup intro onto beat 1), the grid is shifted forward by whole
    beats so the earliest note lands inside the first beat, every later beat
    stays beat-aligned, and relative slot spacing is preserved exactly.

    Guitar mode keeps per-note ends so sustained notes can continue as ties
    across later onsets. Piano mode (whose output must stay a clean
    single-note line without tie walls) clips each note at the next onset
    (ties are fretted-only in this dialect, and re-articulating held chords
    at every onset would clutter the score). Lead-melody mode clips later,
    in ``_clip_notes_at_next_onset`` -- after ``_enforce_single_note``, so
    the slot competition can still compare real pre-clip durations.
    """
    if beat_times is not None:
        mapper = _make_beat_mapper(beat_times)
        positions = [(mapper(n.start), mapper(n.end)) for n in notes]
        beat_shift = 0.0
        if positions:
            earliest = min(p[0] for p in positions)
            if earliest < 0.0:
                # Whole-beat shift: beats stay beat-aligned in the score and
                # pickup spacing is preserved (no crushed negative slots).
                beat_shift = float(math.ceil(-earliest))
        unit_pairs = [
            (
                max(0, int(round((s + beat_shift) * grid))),
                max(0, int(round((e + beat_shift) * grid))),
            )
            for s, e in positions
        ]
    else:
        seconds_per_unit = 60.0 / (bpm * grid)
        unit_pairs = [
            (
                max(0, int(round((n.start - offset_s) / seconds_per_unit))),
                max(0, int(round((n.end - offset_s) / seconds_per_unit))),
            )
            for n in notes
        ]

    chords: dict[int, dict[int, tuple[int, int]]] = {}
    for note, (start_u, end_u) in zip(notes, unit_pairs):
        if end_u <= start_u:
            # Guard against zero/negative durations (short notes under a
            # slow grid unit, or rounding to the same unit): every kept
            # note gets the minimum audible duration of one grid unit.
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
    events: list[_Event],
    bpm: int,
    grid: int,
    max_fret_audio: int | None = None,
    max_span: int = 5,
) -> tuple[dict[int, dict[int, tuple[int, int]]] | None, str | None]:
    """Map event pitches to ``{pitch: (alphaTex string, fret)}`` via tuttut.

    Builds a scratch PrettyMIDI holding exactly the quantized events, runs
    tuttut's Viterbi fingering optimization, and aligns its chord sequence
    with our events. The tuning is built with ``nfrets=MAX_FRET`` so the
    fretboard covers the exact playable range (MIDI 40-86) enforced by
    ``_clamp_pitches_to_guitar``; tuttut's default ``Tuning()`` only spans
    20 frets (MIDI 40-84), which makes its internal out-of-bounds fix
    octave-fold pitches 85/86 and breaks the event alignment.

    When ``max_fret_audio`` is set (the audio transcription path), every
    aligned event additionally passes :func:`_tuttut_entry_playable`, a
    post-fingering guard on tuttut's ACTUAL assigned frets: the MIDI-pitch
    ceiling alone cannot catch voicings like ``(0.1 0.2 21.3 21.5)`` where
    every pitch is at or below ``64 + max_fret_audio`` but the chosen frets
    are not. Rejected events are simply omitted from the returned dict, so
    the caller falls back per-event to the deterministic first-position
    mapping exactly like re-voiced events do. Direct ``.mid``/``.midi``
    uploads (``max_fret_audio=None``) skip the guard entirely and keep
    tuttut's voicings unchanged.

    Returns ``(fingerings, None)`` on full success; ``(fingerings,
    reason)`` when only some events could not be aligned or failed the
    post-fingering guard (their absence from the returned dict makes the
    caller fall back per-event to the deterministic fret-distance
    fingering, which preserves the exact event pitches and enforces unique
    strings, at most 6 per event); or ``(None, reason)`` when tuttut cannot
    be imported, crashes, or returns a mismatched event count -- in that
    case the whole score falls back. The reason is reported to the caller
    instead of being silently swallowed. Never raises.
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
    post_rejects = 0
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
        if max_fret_audio is not None and not _tuttut_entry_playable(
            entry, max_fret_audio, max_span
        ):
            # The chosen frets are unplayable even though every MIDI pitch
            # passed the ceiling: omit the event so the caller's per-event
            # loop re-voices it with the first-position mapping.
            post_rejects += 1
            continue
        result[ev.start] = entry
    problems: list[str] = []
    if mismatches:
        problems.append(
            f"tuttut re-voiced {mismatches} of {len(events)} events (its "
            "fretboard tuning does not cover every pitch)"
        )
    if post_rejects:
        problems.append(
            f"the post-fingering playability guard rejected {post_rejects} of "
            f"{len(events)} events (assigned fret above the audio ceiling "
            f"{max_fret_audio}, a non-open fret span over {max_span} frets, or "
            f"a fret more than {_TUTTUT_FRET_JUMP_MAX} above the lowest "
            "available position)"
        )
    if problems:
        return result, (
            "; also ".join(problems)
            + "; those events use the deterministic fret-distance fallback"
        )
    return result, None


def _min_available_fret(pitch: int) -> int:
    """Lowest fret the pitch can take on ANY string (all strings free).

    Used by the post-fingering guard's "stuck hand" check: same-chord string
    occupations are deliberately ignored, because a rejected event is
    re-voiced as a whole by the deterministic first-position fallback.
    Returns 0 (never rejects) for a pitch outside the fretboard range,
    which cannot happen after ``_clamp_pitches_to_guitar``.
    """
    candidates = [
        pitch - GUITAR_OPEN_STRINGS[s]
        for s in range(1, 7)
        if 0 <= pitch - GUITAR_OPEN_STRINGS[s] <= MAX_FRET
    ]
    return min(candidates) if candidates else 0


def _tuttut_entry_playable(
    entry: dict[int, tuple[int, int]],
    max_fret_audio: int,
    max_span: int,
) -> bool:
    """Post-fingering playability check on tuttut's ACTUAL assigned frets.

    The audio-path fret ceiling (``_drop_above_audio_fret_ceiling``) and the
    chord-span pruning (``_prune_wide_chords``) both judge MIDI pitches /
    first-position estimates, so they cannot catch voicings where tuttut
    parks the hand high even though every pitch is in range -- the observed
    ``风之诗`` failures ``(0.1 0.2 21.3 21.5).8`` (frets 21 with a
    ``max_fret_audio`` of 12) and ``(-.1 10.2 4.3 -.5 0.6).8`` (6-fret
    non-open stretch). An event's mapping is rejected when any of these
    holds:

    * a chosen fret is above ``max_fret_audio``;
    * the non-open fret span (open strings excluded, like
      ``_fret_span``) exceeds ``max_span``;
    * a note's chosen fret is more than ``_TUTTUT_FRET_JUMP_MAX`` above
      the lowest fret its pitch can take on any string -- a "stuck hand"
      at frets 5-7 when frets 0-2 exist (``7.4 5.5 5.6`` instead of
      ``2.3 0.4 0.5``). This rule is exempted ONLY for a COMPACT GRIP: the
      chord has at least two fretted (non-open) notes, its non-open span is
      at most ``_COMPACT_GRIP_SPAN``, and at least one FRETTED note sits
      within 1 fret of its own minimum -- that note forces the hand
      position and the shape is playable up the neck, e.g. C#5 + A3 as
      ``(9.1 7.4)``, where C#5's lowest ``<= max_fret_audio`` position IS
      fret 9 on string 1; rejecting it would fall back to the wider
      first-position stretch ``(9.1 2.3)``. An open string never anchors
      (``(0.1 7.4)`` stays rejected), and the ceiling/span checks above
      always apply.
    """
    frets = [fret for (_string, fret) in entry.values()]
    if any(fret > max_fret_audio for fret in frets):
        return False
    fretted = [f for f in frets if f > 0]
    if len(fretted) >= 2 and max(fretted) - min(fretted) > max_span:
        return False
    # Compact-grip exemption (see the docstring bullet above): at least two
    # fretted notes, a tight non-open shape, and a FRETTED anchor note
    # within 1 fret of its own minimum (the ``if fret > 0`` filter keeps an
    # open string from falsely anchoring an unnecessarily high note).
    compact_grip = (
        len(fretted) >= 2
        and max(fretted) - min(fretted) <= _COMPACT_GRIP_SPAN
        and any(
            fret <= _min_available_fret(pitch) + 1
            for pitch, (_string, fret) in entry.items()
            if fret > 0
        )
    )
    if compact_grip:
        return True
    for pitch, (_string, fret) in entry.items():
        if fret > _min_available_fret(pitch) + _TUTTUT_FRET_JUMP_MAX:
            return False
    return True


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


def _cap_carried_ties(active: dict[int, _ActiveSpan], at: int, cap: int) -> int:
    """Drop stale carried-over ties beyond ``cap``; returns how many dropped.

    Spans started strictly before ``at`` count as carried over: the bass tie
    (lowest pitch) and the highest tie always survive, and the remaining
    slots go to the most recently started ties (louder and higher on ties,
    for deterministic ordering). Dropped spans stop sounding at ``at`` --
    they keep the ties already rendered before ``at`` and free their strings
    immediately after. Used at every change point and at beats starting on
    a barline (see ``_build_segments``), both on the audio path only.
    """
    carried = [s for s in active.values() if s.start < at]
    if len(carried) <= cap:
        return 0
    keep: set[int] = set()
    keep.add(id(min(carried, key=lambda s: s.pitch)))
    keep.add(id(max(carried, key=lambda s: s.pitch)))
    rest = sorted(
        (s for s in carried if id(s) not in keep),
        key=lambda s: (-s.start, -s.velocity, -s.pitch),
    )
    for span in rest[: cap - len(keep)]:
        keep.add(id(span))
    dropped = 0
    for span in carried:
        if id(span) not in keep:
            span.end = at
            active.pop(span.string, None)
            dropped += 1
    return dropped


def _active_content(
    active: dict[int, _ActiveSpan], t: int
) -> tuple[_SegmentNote, ...]:
    """Render the currently sounding spans as beat content (string-sorted).

    Spans started strictly before ``t`` render as carried-over ties.
    """
    return tuple(
        _SegmentNote(
            pitch=span.pitch, string=span.string, fret=span.fret,
            tie=span.start < t, velocity=span.velocity,
        )
        for span in (active[key] for key in sorted(active))
    )


def _beats_new_note_span(
    active: dict[int, _ActiveSpan], t: int, candidate_fret: int
) -> int:
    """Non-open fret span of the beat's newly struck notes plus a candidate.

    Held ties are excluded: only notes struck at change point ``t`` (already
    placed) plus the candidate re-fingering count, mirroring the
    ``max_chord_fret_span`` rule the post-fingering guard applies to whole
    events (open strings excluded from the span).
    """
    frets = [s.fret for s in active.values() if s.start == t and s.fret > 0]
    if candidate_fret > 0:
        frets.append(candidate_fret)
    if len(frets) < 2:
        return 0
    return max(frets) - min(frets)


def _build_segments(
    events: list[_Event],
    fingerings: dict[int, dict[int, tuple[int, int]]],
    measure_units: int,
    max_units: int,
    instrument: str,
    warnings: list[str],
    max_carried_ties: int | None = None,
    refinger_limits: tuple[int, int] | None = None,
) -> list[_Segment]:
    """Slice quantized notes into measure-safe beats with ties and dots.

    Guitar mode keeps sustained notes sounding across later onsets: at every
    change point (a note start or end) a still-sounding note is re-emitted
    as a tie (``-.string``) inside the new chord instead of being re-struck.
    A newly struck note never shares a string with a held note: it prefers
    its own fingering when the string is free, is re-fingered onto another
    free string when occupied, and only when no string is free does the
    held note's tie get terminated (like a real re-strike on guitar).

    When ``max_carried_ties`` is set (the audio path), the number of
    simultaneously carried-over ties per beat is capped -- at change points
    BEFORE new notes claim their strings, and at every beat starting on a
    barline, so a chord ringing across a barline cannot bypass the cap on
    beat 1 of the new bar. The bass tie, the highest tie, and the most
    recently started ties survive; older stale inner ties are terminated so
    strings free up quickly instead of forcing new notes into absurd
    high-fret gymnastics. Afterwards adjacent identical pure-tie beats
    coalesce into one longer tie beat where the combined duration is a
    single representable duration part inside one measure (barline splits
    stay intact).

    When ``refinger_limits`` is set to ``(fret_jump_max, span_max)`` (the
    audio path, ``max_fret_audio`` present), collision re-fingering is
    tightened to the same playability rules as the post-fingering guard: a
    re-fingering that would jump more than ``fret_jump_max`` frets above the
    note's natural fret (5.1 -> 10.2, or the domino 2.3 -> 7.4 -> 5.5 ->
    5.6) or push the beat's newly struck notes beyond a ``span_max``
    non-open fret span (0.2 -> 4.3 next to 12.1) is rejected, and the
    blocking tie is terminated instead so the note keeps its natural
    position. Without it (direct ``.mid`` uploads) the relaxed historical
    guards apply and the output is unchanged.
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
    stale_tie_drops = 0
    carried_tie_cap = (
        max(2, int(max_carried_ties)) if max_carried_ties is not None else None
    )

    for t, next_t in zip(change_points, change_points[1:]):
        # Retire spans that stopped sounding at or before t.
        for span in [s for s in active.values() if s.end <= t]:
            active.pop(span.string, None)

        # Step 3.7 tie declutter: cap the simultaneously carried-over ties
        # BEFORE new notes claim their strings, so freed strings are
        # immediately available to low-position fingerings.
        if carried_tie_cap is not None:
            stale_tie_drops += _cap_carried_ties(active, t, carried_tie_cap)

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
                    # Audio path (refinger_limits set): the relaxed jump
                    # guard of 5 frets let re-fingerings like 5.1 -> 10.2
                    # (jump 5) and the domino 2.3 -> 7.4 -> 5.5 -> 5.6 slip
                    # through, and no span rule applied to the re-fingered
                    # note at all (0.2 -> 4.3 next to 12.1 = 8-fret span).
                    # Tighten both to the post-fingering guard's rules: a
                    # re-fingering may jump at most refinger_limits[0] frets
                    # above the natural fret and must keep the beat's newly
                    # struck notes within a refinger_limits[1]-fret non-open
                    # span; otherwise the blocking tie is terminated instead
                    # and the note keeps its natural position.
                    jump_limit = (
                        refinger_limits[0]
                        if refinger_limits is not None
                        else _MAX_FRET_JUMP
                    )
                    alternative = _free_fingering(
                        note.pitch, occupied, base_fret, max_fret_jump=jump_limit
                    )
                    if alternative is not None and refinger_limits is not None:
                        if (
                            _beats_new_note_span(active, t, alternative[1])
                            > refinger_limits[1]
                        ):
                            alternative = None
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

        content = _active_content(active, t)
        if not content:
            continue  # gap between notes; rendered as rests later

        cursor = t
        first_piece = True
        while cursor < next_t:
            measure_end = (cursor // measure_units + 1) * measure_units
            piece_end = min(next_t, measure_end)
            if carried_tie_cap is not None and cursor % measure_units == 0:
                # Step 3.7 blind spot: barline pure-tie beats bypassed the
                # change-point cap -- the cap only runs at change points, so
                # a chord ringing across a barline (or struck just before one
                # with the next change point beyond it) emitted all of its
                # ties on beat 1 of the new bar. Apply the same cap to every
                # piece starting on a barline; at the interval's own start
                # (cursor == t) this is an idempotent no-op because the
                # change-point cap already ran there.
                dropped = _cap_carried_ties(active, cursor, carried_tie_cap)
                if dropped:
                    stale_tie_drops += dropped
                    content = _active_content(active, t)
                    if not content:
                        break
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
        if refinger_limits is not None:
            warnings.append(
                f"Terminated {fret_cap_terminations} held-note ties rather "
                f"than re-fingering new notes above fret "
                f"{_FREE_FINGERING_MAX_FRET}, more than {refinger_limits[0]} "
                f"frets from their natural position, or beyond a "
                f"{refinger_limits[1]}-fret non-open span on the audio path."
            )
        else:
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
    if stale_tie_drops:
        warnings.append(
            f"Decluttered {stale_tie_drops} stale held-note ties (at most "
            f"{carried_tie_cap} carried-over ties per beat, including beats "
            "that start at a barline, are kept: bass, highest, and most "
            "recent) to free strings for new notes and improve readability."
        )
    if carried_tie_cap is not None and instrument == "guitar":
        segments = _coalesce_pure_tie_segments(segments, measure_units, max_units)
    return segments


def _is_pure_tie_content(content: tuple[_SegmentNote, ...]) -> bool:
    """True when every note in the beat is a carried-over tie."""
    return bool(content) and all(c.tie for c in content)


def _tie_signature(content: tuple[_SegmentNote, ...]) -> tuple[tuple[int, int, int], ...]:
    """Identity of a tie beat: ``(string, fret, pitch)`` per note, string-sorted."""
    return tuple((c.string, c.fret, c.pitch) for c in content)


def _coalesce_pure_tie_segments(
    segments: list[_Segment], measure_units: int, max_units: int
) -> list[_Segment]:
    """Merge adjacent identical pure-tie beats into one longer tie beat.

    A sustained chord whose sounding span is split only by duration
    arithmetic (``_split_dotted`` cannot express e.g. 13 units as a single
    part, so it emits 8+4+1) renders a chain of redundant all-tie beats.
    When two adjacent beats carry the SAME tie content and their combined
    duration is a single representable duration part inside one measure,
    they collapse into one longer tie beat -- the chord's total duration
    extends cleanly. Splits forced by barlines, or by durations that
    genuinely need multiple parts, are preserved.
    """
    merged: list[_Segment] = []
    for seg in segments:
        prev = merged[-1] if merged else None
        if (
            prev is not None
            and prev.start + prev.units == seg.start
            and _is_pure_tie_content(prev.content)
            and _is_pure_tie_content(seg.content)
            and _tie_signature(prev.content) == _tie_signature(seg.content)
        ):
            total = prev.units + seg.units
            parts = _split_dotted(total, max_units)
            same_measure = (
                prev.start // measure_units
                == (prev.start + total - 1) // measure_units
            )
            if same_measure and len(parts) == 1:
                prev.units = total
                prev.base, prev.dots = parts[0]
                continue
        merged.append(seg)
    return merged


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

