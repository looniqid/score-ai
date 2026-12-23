"""Unit tests for the v3.2 harmony inference module (pure Python, no deps).

Key estimation (Krumhansl-Schmuckler) sanity, the sparse-input fallback,
local chord template matching (sustained chord vs passing tone, root
change detection), and the interval-class helpers shared with the
converter's dissonance rules.
"""

from dataclasses import dataclass

from app.services.harmony import (
    KeyEstimate,
    build_harmony,
    diatonic_pcs,
    estimate_key,
    interval_class,
    is_minor_second,
    is_tritone,
)


@dataclass
class _Note:
    start: float
    end: float
    pitch: int
    velocity: int = 100


@dataclass
class _QNote:
    pitch: int
    end: int
    velocity: int = 100


@dataclass
class _Event:
    start: int
    notes: tuple


# --- interval helpers -----------------------------------------------------------


def test_interval_helpers() -> None:
    assert interval_class(60, 61) == 1
    assert interval_class(60, 60) == 0
    assert interval_class(59, 72) == 1  # compound m9 (B3 vs C5)
    assert is_minor_second(47, 48) is True  # B3 vs C3
    assert is_minor_second(59, 72) is True  # B3 vs C5 (m9)
    assert is_minor_second(60, 62) is False
    assert is_tritone(51, 57) is True  # D#3 vs A3
    assert is_tritone(51, 69) is True  # D#3 vs A4
    assert is_tritone(48, 55) is False


# --- key estimation ---------------------------------------------------------------


def test_estimate_key_detects_g_major() -> None:
    notes: list[_Note] = []
    t = 0.0
    # Tonic-heavy G major: long G/B/D chord tones over a G2 bass, short
    # passing A/C/E/F# tones on top (the exact G major scale).
    for _ in range(7):
        for pitch in (55, 59, 62):
            notes.append(_Note(t, t + 2.0, pitch))
        t += 2.0
    for pitch in (69, 60, 64, 66):
        notes.append(_Note(t, t + 0.5, pitch))
        t += 0.5
    notes.append(_Note(0.0, 28.0, 43))  # G2 pedal bass
    key = estimate_key(notes)
    assert key.tonic_pc == 7  # G
    assert key.mode == "major"
    assert key.confidence > 0.6
    scale = diatonic_pcs(key)
    assert scale is not None
    assert {7, 9, 11, 0, 2, 4, 6} == set(scale)  # G A B C D E F#


def test_estimate_key_sparse_input_falls_back_to_none() -> None:
    # Too few notes / pitch classes to define a tonality: graceful None.
    key = estimate_key([_Note(0.0, 1.0, 60), _Note(1.0, 1.0, 64)])
    assert key.tonic_pc is None
    assert key.mode is None
    assert key.confidence == 0.0
    assert diatonic_pcs(key) is None


# --- local chord inference ---------------------------------------------------------


def test_chord_inference_ignores_passing_melody_tone() -> None:
    # C-E-G sustained; a brief passing B4 must NOT flip the label to
    # Cmaj7: duration weighting (the 1-unit passing tone contributes ~0.3
    # weight vs several units of chord tones), the 1.15x hysteresis
    # margin, and the switch gates (no bass change, single onset) all
    # block the flip.
    events = [
        _Event(0, (_QNote(60, 16), _QNote(64, 16), _QNote(67, 16))),
        _Event(12, (_QNote(71, 13),)),  # passing B4, 1 grid unit
    ]
    spans = build_harmony(KeyEstimate(None, None, 0.0), events, grid=4).chord_spans
    assert spans
    for span in spans:
        assert span.root_pc == 0  # C-rooted throughout
        assert 11 not in span.pcs or span.quality != "maj7"


def test_chord_inference_detects_root_change() -> None:
    # C major for one bar, then F major (root in the bass) for two bars:
    # the label switches at the second bar's downbeat (bass change + dense
    # onsets + clear score margin).
    events = [
        _Event(0, (_QNote(48, 16), _QNote(52, 16), _QNote(55, 16))),
        _Event(16, (_QNote(41, 32), _QNote(45, 32), _QNote(48, 32))),
    ]
    harmony = build_harmony(KeyEstimate(None, None, 0.0), events, grid=4)
    assert harmony.chord_spans
    assert harmony.chord_spans[0].root_pc == 0  # C
    assert harmony.chord_spans[-1].root_pc == 5  # F
    assert harmony.chord_at(4) is not None and harmony.chord_at(4).root_pc == 0
    assert harmony.chord_at(20) is not None and harmony.chord_at(20).root_pc == 5


def test_build_harmony_with_too_few_events_has_no_chords() -> None:
    harmony = build_harmony(
        KeyEstimate(None, None, 0.0), [_Event(0, (_QNote(60, 4),))], grid=4
    )
    assert harmony.chord_spans == []
    assert harmony.chord_at(0) is None
    assert harmony.window == 2  # half a beat on the 16th grid


def test_chord_inference_marks_rest_gaps() -> None:
    # A rest gap between two chords breaks the spans (no span covers it).
    events = [
        _Event(0, (_QNote(60, 4), _QNote(64, 4), _QNote(67, 4))),
        _Event(16, (_QNote(60, 4), _QNote(64, 4), _QNote(67, 4))),
    ]
    harmony = build_harmony(KeyEstimate(None, None, 0.0), events, grid=4)
    assert harmony.chord_at(8) is None  # inside the gap
    assert harmony.chord_at(1) is not None
