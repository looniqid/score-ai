"""MIDI -> alphaTex converter for Score-AI (Step 2).

Single-instrument, CPU-friendly, TensorFlow-free pipeline:

1. Load a ``pretty_midi.PrettyMIDI`` (object or ``.mid`` file path).
2. Denoise: drop ghost notes shorter than ``min_note_duration_s``.
3. Quantize onsets/ends onto a 1/8 or 1/16 grid at the target BPM
   (auto-estimated from the MIDI tempo map when not provided).
4. Pack the quantized events into measures according to the time
   signature: gaps become rests, notes longer than a single
   power-of-two duration are split into tied segments (guitar) or
   re-articulated segments (piano), and notes crossing barlines are
   split with ties.
5. Guitar mode: pitches are mapped to ``fret.string`` positions via
   ``tuttut`` (Viterbi fingering optimization) when available, with a
   deterministic first-position fret-distance fallback. Out-of-range
   pitches are octave-shifted (with a warning).
6. Emit alphaTex in the exact dialect rendered by ``/api/mock-score``
   and enforced by ``alphatex_validator.py``.

The alphaTex string is the single source of truth for the frontend
(AGENTS.md constraint 3); raw ``.mid`` data is never sent to alphaTab.
"""

from __future__ import annotations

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


@dataclass
class ConversionResult:
    """Result of a MIDI -> alphaTex conversion."""

    alphatex: str
    warnings: list[str] = field(default_factory=list)
    bpm: int = DEFAULT_BPM


@dataclass
class _Event:
    """A quantized chord event: one or more pitches starting together."""

    start: int  # grid units from t=0 (inclusive)
    end: int  # grid units (exclusive)
    pitches: tuple[int, ...]

# __PART2__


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
) -> ConversionResult:
    """Convert a (transcribed) MIDI into a validated alphaTex document.

    Args:
        midi: A ``pretty_midi.PrettyMIDI`` object or a path to a ``.mid`` file.
        bpm: Target tempo. When ``None`` it is estimated from the MIDI tempo map.
        time_signature: Target time signature like ``"4/4"`` or ``"3/4"``.
        instrument: ``"guitar"`` (fret.string TAB) or ``"piano"`` (pitched notes).
        quantize: ``"8th"`` or ``"16th"`` quantization grid.
        title: Score title used for the ``\\title`` header.
        min_note_duration_s: Ghost-note filter threshold in seconds.
        use_tuttut: Try tuttut's Viterbi fingering optimization for guitar.

    Returns:
        A ``ConversionResult`` with the alphaTex source and human readable warnings.

    Raises:
        ValueError: For invalid arguments.
    """
    warnings: list[str] = []

    if instrument not in ("guitar", "piano"):
        raise ValueError(f"instrument must be 'guitar' or 'piano', got {instrument!r}")
    if quantize not in GRID_CHOICES:
        raise ValueError(f"quantize must be one of {sorted(GRID_CHOICES)}, got {quantize!r}")
    grid = GRID_CHOICES[quantize]
    ts_num, ts_den = _parse_time_signature(time_signature)

    if isinstance(midi, pretty_midi.PrettyMIDI):
        pm = midi
    else:
        pm = pretty_midi.PrettyMIDI(str(midi))

    resolved_bpm = int(bpm) if bpm is not None else _estimate_bpm(pm, warnings)
    if not 20 <= resolved_bpm <= 400:
        raise ValueError(f"bpm {resolved_bpm} is outside the supported range 20-400")

    notes = _collect_notes(pm, warnings)
    kept_notes = [n for n in notes if n.end - n.start >= min_note_duration_s]
    ghost_count = len(notes) - len(kept_notes)
    if ghost_count:
        warnings.append(
            f"Removed {ghost_count} ghost notes shorter than {min_note_duration_s}s."
        )

    events = _quantize_events(kept_notes, resolved_bpm, grid, warnings)
    if instrument == "guitar":
        events = _clamp_pitches_to_guitar(events, warnings)

    measure_units_frac = Fraction(4 * ts_num * grid, ts_den)
    if measure_units_frac.denominator != 1:
        raise ValueError(
            f"time signature {ts_num}/{ts_den} cannot be represented exactly on a 1/{4 * grid} note grid"
        )
    measure_units = int(measure_units_frac)

    fingerings: dict[int, dict[int, tuple[int, int]]] = {}
    if instrument == "guitar" and events:
        if use_tuttut:
            tuttut_result = _tuttut_fingerings(events, resolved_bpm, grid)
            if tuttut_result is None:
                warnings.append(
                    "tuttut fingering optimization unavailable; "
                    "used the deterministic fret-distance fallback."
                )
            else:
                fingerings = tuttut_result
        for ev in events:
            mapping = fingerings.get(ev.start) or _first_position_mapping(ev.pitches, warnings)
            if len(mapping) != len(ev.pitches):
                ev.pitches = tuple(p for p in ev.pitches if p in mapping)
            fingerings[ev.start] = mapping

    measures = _build_measures(
        events,
        measure_units,
        grid,
        instrument,
        fingerings if instrument == "guitar" else None,
    )

    total_units = events[-1].end if events else 0
    n_measures = max(1, -(-total_units // measure_units))
    if not events:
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

# __PART3__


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
    """Estimate the target BPM from the MIDI tempo map."""
    tempos = pm.get_tempo_changes()[1]
    if len(tempos):
        bpm = int(round(float(tempos[0])))
        warnings.append(f"Estimated BPM {bpm} from the MIDI tempo map.")
        return bpm
    warnings.append(f"No tempo information found in the MIDI; using the default {DEFAULT_BPM} BPM.")
    return DEFAULT_BPM


def _collect_notes(pm: pretty_midi.PrettyMIDI, warnings: list[str]) -> list:
    """Collect notes from the (single) non-drum instrument."""
    instruments = [i for i in pm.instruments if not i.is_drum and i.notes]
    if not instruments:
        return []
    if len(instruments) > 1:
        warnings.append(
            f"Merged {len(instruments)} non-drum MIDI tracks into a single-instrument score."
        )
    notes: list = []
    for inst in instruments:
        notes.extend(inst.notes)
    notes.sort(key=lambda n: (n.start, n.pitch))
    return notes


def _quantize_events(notes: list, bpm: int, grid: int, warnings: list[str]) -> list[_Event]:
    """Snap note onsets/ends to the grid and merge simultaneous notes into chords."""
    seconds_per_unit = 60.0 / (bpm * grid)
    chords: dict[int, dict[int, int]] = {}
    for note in notes:
        start_u = max(0, int(round(note.start / seconds_per_unit)))
        end_u = max(0, int(round(note.end / seconds_per_unit)))
        if end_u <= start_u:
            end_u = start_u + 1
        entry = chords.setdefault(start_u, {})
        entry[note.pitch] = max(entry.get(note.pitch, 0), end_u)

    events = [
        _Event(start=start_u, end=max(max(ends.values()), start_u + 1), pitches=tuple(sorted(ends)))
        for start_u, ends in sorted(chords.items())
    ]

    clipped = 0
    for i, ev in enumerate(events[:-1]):
        next_start = events[i + 1].start
        if ev.end > next_start:
            ev.end = max(next_start, ev.start + 1)
            clipped += 1
    if clipped:
        warnings.append(f"Clipped {clipped} notes overlapping the next note onset.")
    return events


def _clamp_pitches_to_guitar(events: list[_Event], warnings: list[str]) -> list[_Event]:
    """Octave-shift pitches into the playable guitar range (E2 .. E4+22)."""
    shifted = 0
    for ev in events:
        clamped = []
        for p in ev.pitches:
            while p < MIN_GUITAR_PITCH:
                p += 12
                shifted += 1
            while p > MAX_GUITAR_PITCH:
                p -= 12
                shifted += 1
            clamped.append(p)
        ev.pitches = tuple(clamped)
    if shifted:
        warnings.append(
            f"Shifted {shifted} notes by octaves to fit the guitar range "
            f"(MIDI {MIN_GUITAR_PITCH}-{MAX_GUITAR_PITCH})."
        )
    return events

# __PART4__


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


def _tuttut_fingerings(
    events: list[_Event], bpm: int, grid: int
) -> dict[int, dict[int, tuple[int, int]]] | None:
    """Map event pitches to ``{pitch: (alphaTex string, fret)}`` via tuttut.

    Builds a scratch PrettyMIDI holding exactly the quantized events, runs
    tuttut's Viterbi fingering optimization, and aligns its chord sequence
    with our events. Returns ``None`` (never raises) when tuttut is
    unavailable or the result cannot be aligned.
    """
    try:
        from pretty_midi import note_name_to_number
        from tuttut.logic.tab import Tab
        from tuttut.logic.theory import Tuning
    except Exception:
        return None

    seconds_per_unit = 60.0 / (bpm * grid)
    scratch = pretty_midi.PrettyMIDI(resolution=480, initial_tempo=bpm)
    instrument = pretty_midi.Instrument(program=GUITAR_PROGRAM)
    for ev in events:
        for p in ev.pitches:
            instrument.notes.append(
                pretty_midi.Note(
                    velocity=100,
                    pitch=int(p),
                    start=ev.start * seconds_per_unit,
                    end=ev.end * seconds_per_unit,
                )
            )
    scratch.instruments.append(instrument)

    try:
        tab = Tab("score_ai_scratch", Tuning(), scratch)
        chords = []
        for measure in tab.tab["measures"]:
            for event in measure["events"]:
                if "notes" in event:
                    chords.append(event["notes"])
    except Exception:
        return None

    if len(chords) != len(events):
        return None

    result: dict[int, dict[int, tuple[int, int]]] = {}
    for ev, notes in zip(events, chords):
        entry: dict[int, tuple[int, int]] = {}
        try:
            for n in notes:
                pitch = int(note_name_to_number(f"{n['degree']}{n['octave']}"))
                # tuttut string index 0 = thinnest string = alphaTex string 1.
                entry[pitch] = (int(n["string"]) + 1, int(n["fret"]))
        except Exception:
            return None
        if set(entry) != set(ev.pitches):
            return None
        result[ev.start] = entry
    return result

# __PART5__


def _split_powers_of_two(total: int, cap: int) -> list[int]:
    """Decompose ``total`` into power-of-two parts, each at most ``cap``."""
    parts: list[int] = []
    remaining = total
    while remaining > 0:
        power = 1 << (remaining.bit_length() - 1)
        if power > cap:
            power = cap
        parts.append(power)
        remaining -= power
    return parts


def _build_segments(
    events: list[_Event], measure_units: int, max_units: int
) -> list[tuple[int, int, tuple[int, ...], int, bool]]:
    """Split events into power-of-two segments that never cross barlines.

    Each segment is ``(start, units, pitches, event_start, tie)`` where
    ``tie`` marks continuation segments of a note (rendered as ``-.string``
    in guitar mode and re-articulated in piano mode).
    """
    segments: list[tuple[int, int, tuple[int, ...], int, bool]] = []
    for ev in events:
        cursor = ev.start
        emitted = False
        while cursor < ev.end:
            measure_end = (cursor // measure_units + 1) * measure_units
            piece_end = min(ev.end, measure_end)
            for part in _split_powers_of_two(piece_end - cursor, max_units):
                segments.append((cursor, part, ev.pitches, ev.start, emitted))
                cursor += part
                emitted = True
    return segments


def _units_to_duration(units: int, grid: int) -> int:
    """Convert grid units into an alphaTex duration denominator."""
    return 4 * grid // units


def _render_beat(
    pitches: tuple[int, ...],
    duration: int,
    tie: bool,
    instrument: str,
    finger: dict[int, tuple[int, int]] | None,
) -> str:
    """Render one beat token (single note, chord, or tie continuation)."""
    if instrument == "piano":
        # Piano continuations are re-articulated (alphaTex ties are
        # fretted-string-only in this dialect).
        names = [_pitch_to_name(p) for p in pitches]
        if len(names) == 1:
            return f"{names[0]}.{duration}"
        return "(" + " ".join(names) + f").{duration}"

    assert finger is not None
    positions = [finger[p] for p in pitches if p in finger]
    if not positions:
        return f"r.{duration}"
    if tie:
        if len(positions) == 1:
            return f"-.{positions[0][0]}.{duration}"
        return "(" + " ".join(f"-.{s}" for s, _ in positions) + f").{duration}"
    if len(positions) == 1:
        string, fret = positions[0]
        return f"{fret}.{string}.{duration}"
    return "(" + " ".join(f"{fret}.{string}" for string, fret in positions) + f").{duration}"


def _build_measures(
    events: list[_Event],
    measure_units: int,
    grid: int,
    instrument: str,
    fingerings: dict[int, dict[int, tuple[int, int]]] | None,
) -> list[str]:
    """Assemble the final measure strings (rests fill all gaps)."""
    max_units = 4 * grid  # whole note
    segments = _build_segments(events, measure_units, max_units)
    total_units = segments[-1][0] + segments[-1][1] if segments else 0
    n_measures = max(1, -(-total_units // measure_units))  # ceil division

    measures: list[str] = []
    seg_index = 0
    pos = 0
    for m in range(n_measures):
        measure_end = (m + 1) * measure_units
        tokens: list[str] = []
        while pos < measure_end:
            if seg_index < len(segments) and segments[seg_index][0] == pos:
                start, units, pitches, event_start, tie = segments[seg_index]
                seg_index += 1
                finger = fingerings.get(event_start, {}) if fingerings is not None else None
                tokens.append(
                    _render_beat(pitches, _units_to_duration(units, grid), tie, instrument, finger)
                )
                pos += units
            else:
                next_start = segments[seg_index][0] if seg_index < len(segments) else measure_end
                gap_end = min(next_start, measure_end)
                for part in _split_powers_of_two(gap_end - pos, max_units):
                    tokens.append(f"r.{_units_to_duration(part, grid)}")
                pos = gap_end
        measures.append(" ".join(tokens))
    return measures


def _pitch_to_name(pitch: int) -> str:
    """Scientific pitch name (C4 == MIDI 60) as accepted by alphaTab."""
    return f"{PITCH_NAMES[pitch % 12]}{pitch // 12 - 1}"


def _escape_title(title: str) -> str:
    return title.replace('"', "'").replace("\\", "")
