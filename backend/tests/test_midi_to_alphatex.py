"""Unit tests for the MIDI -> alphaTex converter (Step 2).

Every test converts a synthetic PrettyMIDI and then feeds the generated
alphaTex back through the deterministic validator (round-trip check),
which is the strongest guarantee that the converter only ever emits
alphaTab-renderable output.
"""

import pretty_midi
import pytest
import re

from app.services.alphatex_validator import validate_alphatex
from app.services.midi_to_alphatex import (
    _extract_lead_melody,
    _make_beat_mapper,
    _reconcile_beats,
    _sanitize_beat_times,
    _subdivide_beats,
    _thin_beats,
    _tuttut_fingerings,
    convert_midi_to_alphatex,
)


def _make_midi(spec: list[tuple[float, float, int]], bpm: int = 90, program: int = 25):
    """Build a PrettyMIDI from (start_beat, length_beats, pitch) tuples."""
    pm = pretty_midi.PrettyMIDI(initial_tempo=bpm, resolution=480)
    instrument = pretty_midi.Instrument(program=program, is_drum=False)
    seconds_per_beat = 60.0 / bpm
    for start, length, pitch in spec:
        instrument.notes.append(
            pretty_midi.Note(
                velocity=100,
                pitch=pitch,
                start=start * seconds_per_beat,
                end=(start + length) * seconds_per_beat,
            )
        )
    pm.instruments.append(instrument)
    return pm


def _convert_and_validate(midi, **kwargs):
    result = convert_midi_to_alphatex(midi, **kwargs)
    validation = validate_alphatex(result.alphatex)
    assert validation.valid, f"converter output invalid: {validation.errors}"
    return result


def test_four_quarter_notes_produce_one_valid_measure() -> None:
    midi = _make_midi([(0, 1, 60), (1, 1, 62), (2, 1, 64), (3, 1, 65)])
    result = _convert_and_validate(midi)
    assert "\\tempo 90" in result.alphatex
    assert "\\instrument 25" in result.alphatex
    assert "|" not in result.alphatex  # single measure
    assert "r." not in result.alphatex  # measure fully filled with notes


def test_3_4_time_signature_produces_valid_measures() -> None:
    midi = _make_midi([(0, 1, 60), (1, 1, 62), (2, 1, 64)])
    result = _convert_and_validate(midi, time_signature="3/4")
    assert "\\ts 3 4" in result.alphatex


def test_gaps_become_rests() -> None:
    midi = _make_midi([(0, 1, 60), (3, 1, 64)])
    result = _convert_and_validate(midi)
    assert "r.2" in result.alphatex  # two-beat gap -> half rest


def test_dotted_note_length_uses_dotted_duration_without_tie_split() -> None:
    midi = _make_midi([(0, 1.5, 60)])
    result = _convert_and_validate(midi)
    assert "{d}" in result.alphatex
    assert "-." not in result.alphatex  # dotted lengths no longer split into tie chains


def test_note_crossing_barline_is_split_with_tie() -> None:
    midi = _make_midi([(0, 1, 60), (1, 1, 62), (2, 1, 64), (3, 2, 65)])
    result = _convert_and_validate(midi)
    assert result.alphatex.count("|") == 1  # two measures
    assert "-." in result.alphatex


def test_simultaneous_notes_render_as_chord() -> None:
    midi = _make_midi([(0, 1, 60), (0, 1, 64), (0, 1, 67)])
    result = _convert_and_validate(midi)
    assert "(" in result.alphatex and ")." in result.alphatex


def test_piano_mode_uses_pitched_notes() -> None:
    midi = _make_midi([(0, 1, 60), (1, 1, 62), (2, 1, 64), (3, 1, 65)])
    result = _convert_and_validate(midi, instrument="piano")
    assert "\\instrument 1" in result.alphatex
    assert "c4.4" in result.alphatex
    assert "3.2.4" not in result.alphatex


def test_ghost_notes_are_removed_with_warning() -> None:
    pm = pretty_midi.PrettyMIDI(initial_tempo=90, resolution=480)
    instrument = pretty_midi.Instrument(program=25)
    instrument.notes.append(pretty_midi.Note(velocity=100, pitch=88, start=0.0, end=0.02))
    instrument.notes.append(pretty_midi.Note(velocity=100, pitch=60, start=0.0, end=60.0 / 90))
    pm.instruments.append(instrument)
    result = _convert_and_validate(pm)
    assert any("ghost" in w for w in result.warnings)


def test_empty_midi_produces_rest_measure_with_warning() -> None:
    pm = pretty_midi.PrettyMIDI(initial_tempo=90)
    result = _convert_and_validate(pm)
    assert "r." in result.alphatex
    assert any("No notes" in w for w in result.warnings)


def test_bpm_is_estimated_from_midi_tempo() -> None:
    midi = _make_midi([(0, 1, 60), (1, 1, 62), (2, 1, 64), (3, 1, 65)], bpm=120)
    result = _convert_and_validate(midi)
    assert "\\tempo 120" in result.alphatex
    assert any("Estimated" in w for w in result.warnings)


def test_manual_bpm_overrides_estimation() -> None:
    midi = _make_midi([(0, 1, 60), (1, 1, 62), (2, 1, 64), (3, 1, 65)], bpm=120)
    result = _convert_and_validate(midi, bpm=60)
    assert "\\tempo 60" in result.alphatex


def test_eighth_quantization_grid() -> None:
    midi = _make_midi([(0, 0.5, 60), (0.5, 0.5, 62), (1, 1, 64)])
    result = _convert_and_validate(midi, quantize="8th")
    assert "r." in result.alphatex  # second half of the measure is padded with rests


def test_out_of_range_pitches_are_octave_shifted() -> None:
    midi = _make_midi([(0, 1, 100), (1, 1, 30), (2, 1, 64), (3, 1, 65)])
    result = _convert_and_validate(midi)
    assert any("octaves" in w for w in result.warnings)


def test_invalid_arguments_raise_value_errors() -> None:
    midi = _make_midi([(0, 1, 60)])
    with pytest.raises(ValueError):
        convert_midi_to_alphatex(midi, instrument="viola")
    with pytest.raises(ValueError):
        convert_midi_to_alphatex(midi, quantize="32nd")
    with pytest.raises(ValueError):
        convert_midi_to_alphatex(midi, time_signature="4/3")


# --- Step 3.3: conversion quality (dedupe, ties, dots, BPM) ------------------


def _chord_groups(alphatex: str) -> list[list[str]]:
    """Inner note tokens of every chord in the alphaTex body."""
    return [m.group(1).split() for m in re.finditer(r"\(([^)]*)\)", alphatex)]


def test_duplicate_pitches_after_octave_clamp_are_deduped() -> None:
    # 98 and 110 both clamp to 86 (MIDI 86 is the max guitar pitch).
    spec = [(0, 1, pitch) for pitch in (98, 110, 60, 62, 64, 65, 67, 69)]
    midi = _make_midi(spec)
    result = _convert_and_validate(midi, use_tuttut=False)
    for group in _chord_groups(result.alphatex):
        assert len(group) <= 6
        strings = [token.split(".")[1] for token in group]
        assert len(strings) == len(set(strings)), f"duplicate string in {group}"
    assert any("duplicate pitches" in w for w in result.warnings)


def test_same_pitch_fragments_are_merged_and_tied() -> None:
    # basic-pitch style re-onset: two 60 fragments with a 40 ms gap.
    pm = pretty_midi.PrettyMIDI(initial_tempo=120, resolution=480)
    inst = pretty_midi.Instrument(program=25)
    inst.notes.append(pretty_midi.Note(velocity=100, pitch=60, start=0.0, end=0.48))
    inst.notes.append(pretty_midi.Note(velocity=100, pitch=60, start=0.52, end=0.98))
    inst.notes.append(pretty_midi.Note(velocity=90, pitch=64, start=0.5, end=1.0))
    pm.instruments.append(inst)
    result = _convert_and_validate(pm, use_tuttut=False)
    assert any("Merged" in w for w in result.warnings)
    # Pitch 60 (fret 1, string 2) is struck exactly once, then tied.
    assert result.alphatex.count("1.2.") == 1
    assert "-.2)" in result.alphatex  # tie inside the second-beat chord


def test_sustained_bass_is_tied_not_restruck() -> None:
    pm = pretty_midi.PrettyMIDI(initial_tempo=120, resolution=480)
    inst = pretty_midi.Instrument(program=25)
    inst.notes.append(pretty_midi.Note(velocity=100, pitch=40, start=0.0, end=2.0))
    for i, pitch in enumerate((60, 62, 64)):
        inst.notes.append(
            pretty_midi.Note(
                velocity=90, pitch=pitch, start=0.5 * (i + 1), end=0.5 * (i + 2)
            )
        )
    pm.instruments.append(inst)
    result = _convert_and_validate(pm, use_tuttut=False)
    # E2 (open string 6) is struck exactly once, then tied under the melody.
    assert result.alphatex.count("0.6.") == 1
    assert result.alphatex.count("-.6") == 3
    assert " -.6)" in result.alphatex  # mixed struck + tied chord


def test_chord_voices_are_capped_with_priority() -> None:
    pm = pretty_midi.PrettyMIDI(initial_tempo=90, resolution=480)
    inst = pretty_midi.Instrument(program=25)
    spb = 60.0 / 90
    velocities = {40: 100, 45: 90, 50: 80, 55: 70, 59: 60, 62: 50, 64: 40, 67: 100}
    for pitch, vel in velocities.items():
        inst.notes.append(pretty_midi.Note(velocity=vel, pitch=pitch, start=0.0, end=spb))
    pm.instruments.append(inst)
    result = _convert_and_validate(pm, use_tuttut=False, max_chord_fret_span=22)
    for group in _chord_groups(result.alphatex):
        assert len(group) <= 6
    assert any("chord voices" in w for w in result.warnings)


def test_wide_fret_span_chord_prunes_inner_voices() -> None:
    # Frets 0 (open E2), 3, 2, and 10: the middle voices get pruned until
    # the fretted-note span fits one hand span.
    pm = pretty_midi.PrettyMIDI(initial_tempo=90, resolution=480)
    inst = pretty_midi.Instrument(program=25)
    spb = 60.0 / 90
    for pitch, vel in ((40, 100), (48, 30), (52, 30), (74, 100)):
        inst.notes.append(pretty_midi.Note(velocity=vel, pitch=pitch, start=0.0, end=spb))
    pm.instruments.append(inst)
    result = _convert_and_validate(pm, use_tuttut=False)
    groups = _chord_groups(result.alphatex)
    assert len(groups[0]) == 2  # only bass + melody survive the span pruning
    assert any("inner chord voices" in w for w in result.warnings)


def test_open_string_with_high_fret_is_not_pruned() -> None:
    # Open E2 (fret 0, excluded from the span) + D5 (fret 10): span is 0.
    pm = pretty_midi.PrettyMIDI(initial_tempo=90, resolution=480)
    inst = pretty_midi.Instrument(program=25)
    spb = 60.0 / 90
    for pitch in (40, 74):
        inst.notes.append(pretty_midi.Note(velocity=100, pitch=pitch, start=0.0, end=spb))
    pm.instruments.append(inst)
    result = _convert_and_validate(pm, use_tuttut=False)
    groups = _chord_groups(result.alphatex)
    assert len(groups[0]) == 2
    assert not any("inner chord voices" in w for w in result.warnings)


def test_low_velocity_notes_are_filtered() -> None:
    pm = pretty_midi.PrettyMIDI(initial_tempo=90, resolution=480)
    inst = pretty_midi.Instrument(program=25)
    spb = 60.0 / 90
    inst.notes.append(pretty_midi.Note(velocity=100, pitch=60, start=0.0, end=spb))
    inst.notes.append(pretty_midi.Note(velocity=5, pitch=88, start=0.0, end=spb))
    pm.instruments.append(inst)
    result = _convert_and_validate(pm, use_tuttut=False, min_note_velocity=20)
    assert any("velocity" in w for w in result.warnings)
    # Pitch 88 clamps to 76 -> fret 12 on string 1; it must be gone.
    assert "12.1" not in result.alphatex


def test_beat_track_bpm_estimation_from_onsets() -> None:
    # 16 quarter-note onsets at 120 BPM: enough signal for beat tracking.
    midi = _make_midi([(i, 1, 60 + i % 5) for i in range(16)], bpm=120)
    result = _convert_and_validate(midi)
    assert 55 <= result.bpm <= 160  # folding keeps the estimate in range
    assert any("onsets" in w for w in result.warnings)


def test_beat_track_bpm_does_not_double_slow_songs() -> None:
    # Onsets every second (~60 BPM): with the preferred minimum at 55 the
    # estimate must NOT be doubled up into 120-126 BPM anymore.
    midi = _make_midi([(i * 2, 2, 60 + i % 5) for i in range(16)], bpm=60)
    result = _convert_and_validate(midi)
    # ~60 BPM (allowing rounding/estimation noise), certainly not ~120+.
    assert 55 <= result.bpm <= 75


def test_fold_bpm_unit_semantics() -> None:
    from app.services.midi_to_alphatex import _fold_bpm

    # Default preferred range (Step 3.4): slow songs stay unfolded...
    assert _fold_bpm(63, 55, 160) == (63, False)
    assert _fold_bpm(60, 55, 160) == (60, False)
    # ...and only truly extreme estimates are folded.
    assert _fold_bpm(63, 80, 160) == (126, True)
    assert _fold_bpm(200, 55, 160) == (100, True)
    assert _fold_bpm(120, 55, 160) == (120, False)
    assert _fold_bpm(40, 55, 160) == (80, True)
    assert _fold_bpm(400, 55, 160) == (100, True)  # two halvings


def test_manual_bpm_is_never_folded() -> None:
    midi = _make_midi([(i, 1, 60 + i % 5) for i in range(16)], bpm=120)
    result = _convert_and_validate(midi, bpm=63)
    assert "\\tempo 63" in result.alphatex
    assert not any("folded" in w for w in result.warnings)


# --- Step 3.4: harmonic overtone suppression --------------------------------


def _midi_with_notes(
    spec: list[tuple[float, float, int, int]], bpm: int = 90
) -> pretty_midi.PrettyMIDI:
    """Build a PrettyMIDI from (start_beat, length_beats, pitch, velocity)."""
    pm = pretty_midi.PrettyMIDI(initial_tempo=bpm, resolution=480)
    inst = pretty_midi.Instrument(program=25)
    spb = 60.0 / bpm
    for start, length, pitch, velocity in spec:
        inst.notes.append(
            pretty_midi.Note(
                velocity=velocity,
                pitch=pitch,
                start=start * spb,
                end=(start + length) * spb,
            )
        )
    pm.instruments.append(inst)
    return pm


def test_weak_octave_overtone_is_dropped_with_warning() -> None:
    # C4 (vel 100) + a faint C5 (vel 60) starting 10 ms later: the C5 is a
    # basic-pitch harmonic artifact and must be suppressed.
    midi = _midi_with_notes([(0, 1, 60, 100), (0.0001, 1, 72, 60)])
    result = _convert_and_validate(
        midi, use_tuttut=False, overtone_filter_enabled=True
    )
    assert any("harmonic overtones" in w for w in result.warnings)
    # No chord: only the fundamental survives.
    assert "(" not in result.alphatex


def test_weak_19th_overtone_is_dropped() -> None:
    # C4 (vel 100) + a faint G5 (+19 semitones, vel 70) 20 ms later.
    midi = _midi_with_notes([(0, 1, 60, 100), (0.0003, 1, 79, 70)])
    result = _convert_and_validate(
        midi, use_tuttut=False, overtone_filter_enabled=True
    )
    assert any("harmonic overtones" in w for w in result.warnings)
    assert "(" not in result.alphatex


def test_strong_octave_is_kept() -> None:
    # A deliberately played, loud octave (vel 100 on both notes) must never
    # be removed by the overtone filter.
    midi = _midi_with_notes([(0, 1, 60, 100), (0.0001, 1, 72, 100)])
    result = _convert_and_validate(
        midi, use_tuttut=False, overtone_filter_enabled=True
    )
    assert not any("harmonic overtones" in w for w in result.warnings)
    assert "(" in result.alphatex  # both notes render as a chord


def test_overtone_outside_onset_window_is_kept() -> None:
    # A note an octave up starting after the fundamental has fully ended
    # (300 ms later: outside both the 50 ms onset window and the sustain
    # span) is a melody move, not an overtone.
    midi = _midi_with_notes([(0, 0.3, 60, 100), (0.5, 1, 72, 60)], bpm=60)
    result = _convert_and_validate(
        midi,
        use_tuttut=False,
        overtone_filter_enabled=True,
        overtone_onset_window_s=0.05,
    )
    assert not any("harmonic overtones" in w for w in result.warnings)


def test_overtone_filter_can_be_disabled() -> None:
    midi = _midi_with_notes([(0, 1, 60, 100), (0.0001, 1, 72, 60)])
    result = _convert_and_validate(
        midi, use_tuttut=False, overtone_filter_enabled=False
    )
    assert not any("harmonic overtones" in w for w in result.warnings)
    assert "(" in result.alphatex


def test_overtone_starting_before_fundamental_is_dropped() -> None:
    # basic-pitch can trigger the +12 ghost slightly BEFORE the fundamental:
    # the onset window is symmetric (abs), so a faint C5 starting 20 ms early
    # is still recognized as an overtone of the C4.
    spb = 60.0 / 90
    pm = pretty_midi.PrettyMIDI(initial_tempo=90, resolution=480)
    inst = pretty_midi.Instrument(program=25)
    inst.notes.append(
        pretty_midi.Note(velocity=100, pitch=60, start=0.15 * spb, end=1.0)
    )
    inst.notes.append(
        pretty_midi.Note(velocity=60, pitch=72, start=0.15 * spb - 0.02, end=1.0)
    )
    pm.instruments.append(inst)
    result = _convert_and_validate(
        pm, use_tuttut=False, overtone_filter_enabled=True
    )
    assert any("harmonic overtones" in w for w in result.warnings)
    assert "(" not in result.alphatex  # only the fundamental survives


def test_strong_octave_starting_before_fundamental_is_kept() -> None:
    # Symmetric window, but a loud octave is a real doubled note: kept.
    spb = 60.0 / 90
    pm = pretty_midi.PrettyMIDI(initial_tempo=90, resolution=480)
    inst = pretty_midi.Instrument(program=25)
    inst.notes.append(
        pretty_midi.Note(velocity=100, pitch=60, start=0.15 * spb, end=1.0)
    )
    inst.notes.append(
        pretty_midi.Note(velocity=100, pitch=72, start=0.15 * spb - 0.02, end=1.0)
    )
    pm.instruments.append(inst)
    result = _convert_and_validate(
        pm, use_tuttut=False, overtone_filter_enabled=True
    )
    assert not any("harmonic overtones" in w for w in result.warnings)
    assert "(" in result.alphatex


# --- Step 3.4: delayed sustain overtones --------------------------------------


def test_delayed_sustain_overtone_is_suppressed() -> None:
    # C4 (vel 100) sustains for a full beat; a faint C5 (+12, vel 60) starts
    # 200 ms into the sustain -- far past the 50 ms onset window. The
    # delayed-sustain rule must still recognize and drop it.
    spb = 60.0 / 90
    pm = pretty_midi.PrettyMIDI(initial_tempo=90, resolution=480)
    inst = pretty_midi.Instrument(program=25)
    inst.notes.append(
        pretty_midi.Note(velocity=100, pitch=60, start=0.0, end=1.0 * spb)
    )
    inst.notes.append(
        pretty_midi.Note(velocity=60, pitch=72, start=0.2, end=1.0 * spb)
    )
    pm.instruments.append(inst)
    result = _convert_and_validate(pm, use_tuttut=False, overtone_filter_enabled=True)
    assert any("delayed sustain" in w for w in result.warnings)
    assert any("harmonic overtones" in w for w in result.warnings)
    assert "(" not in result.alphatex  # only the fundamental survives


def test_loud_delayed_octave_over_sustain_is_kept() -> None:
    # Same timing, but the delayed octave is louder than the sustaining
    # fundamental: a real played octave, never suppressed.
    spb = 60.0 / 90
    pm = pretty_midi.PrettyMIDI(initial_tempo=90, resolution=480)
    inst = pretty_midi.Instrument(program=25)
    inst.notes.append(
        pretty_midi.Note(velocity=100, pitch=60, start=0.0, end=1.0 * spb)
    )
    inst.notes.append(
        pretty_midi.Note(velocity=101, pitch=72, start=0.2, end=1.0 * spb)
    )
    pm.instruments.append(inst)
    result = _convert_and_validate(pm, use_tuttut=False, overtone_filter_enabled=True)
    assert not any("harmonic overtones" in w for w in result.warnings)
    assert "(" in result.alphatex  # the doubled octave survives as a chord


def test_consecutive_octave_starting_at_fundamental_end_is_kept() -> None:
    # Strict sustain boundary: the C5 starts exactly when the C4 ends, so it
    # is a legitimate consecutive octave note, not a delayed sustain overtone.
    spb = 60.0 / 90
    pm = pretty_midi.PrettyMIDI(initial_tempo=90, resolution=480)
    inst = pretty_midi.Instrument(program=25)
    inst.notes.append(
        pretty_midi.Note(velocity=60, pitch=60, start=0.0, end=1.0 * spb)
    )
    inst.notes.append(
        pretty_midi.Note(velocity=60, pitch=72, start=1.0 * spb, end=2.0 * spb)
    )
    pm.instruments.append(inst)
    result = _convert_and_validate(pm, use_tuttut=False, overtone_filter_enabled=True)
    assert not any("harmonic overtones" in w for w in result.warnings)


# --- Step 3.4: lead melody mode ---------------------------------------------


def test_lead_mode_extracts_single_note_line_from_chords() -> None:
    # Four beats, each a 3-note chord with a different top note (the C major
    # run C4-E4-G4-F4 on top of C3/G3); lead mode keeps only the top notes.
    # Top notes must differ per beat: contiguous same-pitch notes would be
    # merged into one held note by the pre-lead same-pitch merge step.
    top_notes = (60, 62, 64, 65)
    spec: list[tuple[float, float, int, int]] = []
    for beat, top in enumerate(top_notes):
        for pitch, vel in ((48, 90), (55, 100), (top, 80)):
            spec.append((beat, 1, pitch, vel))
    midi = _midi_with_notes(spec)
    result = _convert_and_validate(midi, use_tuttut=False, mode="lead")
    assert any("Lead melody mode" in w for w in result.warnings)
    # Single-note line: no chord parentheses anywhere in the note body.
    body = result.alphatex.split(".\n", 1)[1]
    assert "(" not in body
    # Exactly four struck melody notes (one per beat) and no tie walls.
    tokens = re.findall(r"\d+\.\d+\.\d+", body)
    assert len(tokens) == 4
    assert "-." not in body


def test_lead_mode_clips_sustained_notes_at_next_onset() -> None:
    # A long held note crossing a later melody onset is clipped (like piano
    # mode) instead of producing guitar tie walls.
    midi = _midi_with_notes([(0, 3, 60, 100), (1, 1, 62, 90), (2, 1, 64, 90)])
    result = _convert_and_validate(midi, use_tuttut=False, mode="lead")
    assert "-." not in result.alphatex


def test_invalid_mode_raises_value_error() -> None:
    midi = _make_midi([(0, 1, 60)])
    with pytest.raises(ValueError):
        convert_midi_to_alphatex(midi, mode="banjo")


def test_full_mode_default_stacks_chords() -> None:
    # Backwards compatibility: the default mode still stacks full chords.
    midi = _midi_with_notes([(0, 1, 48, 90), (0, 1, 55, 100), (0, 1, 60, 80)])
    result = _convert_and_validate(midi, use_tuttut=False)
    assert "(" in result.alphatex
    assert not any("Lead melody mode" in w for w in result.warnings)


# --- Step 3.4: lingering-tie fret cap ----------------------------------------


def test_free_fingering_never_exceeds_fret_cap() -> None:
    # Strings 2-5 are held by open-string notes (B3/G3/D3/A2) while a new
    # C4 arrives: the only un-capped free placement would be fret 20 on
    # string 6. The converter must instead terminate a held tie and keep
    # the new note at its base fingering (fret 1, string 2).
    spb = 60.0 / 90
    pm = pretty_midi.PrettyMIDI(initial_tempo=90, resolution=480)
    inst = pretty_midi.Instrument(program=25)
    for pitch in (59, 55, 50, 45):  # open strings 2-5, held for 4 beats
        inst.notes.append(
            pretty_midi.Note(velocity=90, pitch=pitch, start=0.0, end=4 * spb)
        )
    inst.notes.append(
        pretty_midi.Note(velocity=100, pitch=60, start=spb, end=2 * spb)
    )
    pm.instruments.append(inst)
    result = _convert_and_validate(pm, use_tuttut=False)
    assert "20.6" not in result.alphatex  # no absurd high-fret re-fingering
    assert any("above fret" in w for w in result.warnings)


def test_free_fingering_fret_cap_unit_semantics() -> None:
    from app.services.midi_to_alphatex import (
        _FREE_FINGERING_MAX_FRET,
        _MAX_FRET_JUMP,
        _free_fingering,
    )

    # Pitch 60 with strings 2-5 occupied: only string 6 remains, at fret 20.
    occupied = {2, 3, 4, 5}
    assert _free_fingering(60, occupied) is None
    assert _free_fingering(60, occupied, max_fret=22, max_fret_jump=22) == (6, 20)
    # In-cap placements are still found on free strings.
    assert _free_fingering(64, set()) == (1, 0)
    assert _FREE_FINGERING_MAX_FRET == 12
    assert _MAX_FRET_JUMP == 5


def test_free_fingering_rejects_large_fret_jumps() -> None:
    from app.services.midi_to_alphatex import _free_fingering

    # Pitch 64 (E4) naturally sits at fret 0 on string 1; string 1 is held
    # by a decaying tie. The only free placements are fret 5 (string 2) and
    # fret 9 (string 3): fret 5 is exactly base_fret + 5 and is accepted...
    assert _free_fingering(64, {1}, base_fret=0) == (2, 5)
    # ...but with a tighter jump limit (4) every placement is rejected.
    assert _free_fingering(64, {1}, base_fret=0, max_fret_jump=4) is None
    # Without a known base fret the jump guard does not apply (fret cap only).
    assert _free_fingering(64, {1}) == (2, 5)


def test_free_fingering_jump_guard_terminates_tie_instead() -> None:
    # A decaying E4 (string 1, fret 0) is held while a new C5 (natural
    # fret 8 on string 1) is struck: the only free placements would be
    # fret 13+ (above the fret-12 cap and a 5+ fret jump). The converter
    # must terminate the held tie and re-strike C5 at its natural position
    # (8.1) instead of re-fingering it into the weeds.
    spb = 60.0 / 90
    pm = pretty_midi.PrettyMIDI(initial_tempo=90, resolution=480)
    inst = pretty_midi.Instrument(program=25)
    inst.notes.append(
        pretty_midi.Note(velocity=90, pitch=64, start=0.0, end=4 * spb)
    )
    inst.notes.append(
        pretty_midi.Note(velocity=100, pitch=72, start=spb, end=2 * spb)
    )
    pm.instruments.append(inst)
    result = _convert_and_validate(pm, use_tuttut=False)
    assert "13.2" not in result.alphatex  # no high-fret re-fingering
    assert "8.1." in result.alphatex  # C5 re-struck at its natural position
    assert any("above fret" in w for w in result.warnings)




# --- Step 3.4b: lead-mode single-note enforcement & clustering window ---------


def test_lead_mode_enforces_single_note_per_grid_slot() -> None:
    # Two onsets 30 ms apart: with a narrow 20 ms cluster window they survive
    # the pre-quantization lead extraction as separate notes, but the 16th
    # grid snaps both onto unit 0. The strict single-note pass must keep only
    # the highest pitch -- no chords, no duplicate-pitch / inner-voice /
    # fret-span warnings can ever appear in lead mode.
    midi = _midi_with_notes([(0, 1, 60, 100), (0.1, 1, 67, 90), (1, 1, 64, 90)])
    result = _convert_and_validate(
        midi, use_tuttut=False, mode="lead", lead_cluster_window_s=0.02
    )
    assert any("quantized onto the same grid slot" in w for w in result.warnings)
    body = result.alphatex.split(".\n", 1)[1]
    assert "(" not in body  # never a chord
    assert not any("duplicate pitches" in w for w in result.warnings)
    assert not any("inner chord voices" in w for w in result.warnings)
    assert not any("wider fret spans" in w for w in result.warnings)
    # The 67 (G4) won the first slot; 64 (E4) starts the second beat.
    assert "3.1" in body  # G4 = fret 3 on string 1


def test_lead_cluster_window_collapses_rolled_arpeggios() -> None:
    # A rolled fingerstyle arpeggio smears its onsets: bass at t=0 and a
    # louder melody 70 ms later. A 100 ms window treats them as one cluster
    # and keeps only the melody; a narrow 20 ms window keeps both. (The
    # melody must be the stronger note: under the weighted scorer, a
    # softer, shorter note exactly +12/+19/+24 above the bass would be
    # treated as a leaked overtone and lose -- by design.)
    notes = [
        pretty_midi.Note(velocity=80, pitch=48, start=0.0, end=0.5),
        pretty_midi.Note(velocity=90, pitch=72, start=0.07, end=0.5),
    ]
    wide = _extract_lead_melody(notes, [], 0.1)
    assert [n.pitch for n in wide] == [72]
    narrow = _extract_lead_melody(list(notes), [], 0.02)
    assert [n.pitch for n in narrow] == [48, 72]


def test_notes_70ms_apart_survive_default_50ms_cluster_window() -> None:
    # Two real melody notes 70 ms apart (hammer-on / slide speed) must stay
    # separate notes under the 50 ms default clustering window.
    notes = [
        pretty_midi.Note(velocity=100, pitch=64, start=0.00, end=0.30),
        pretty_midi.Note(velocity=100, pitch=65, start=0.07, end=0.37),
    ]
    melody = _extract_lead_melody(notes, [], 0.05)
    assert [n.pitch for n in melody] == [64, 65]


# --- Step 3.4b: weighted lead-melody scoring ----------------------------------


def test_lead_scoring_prefers_strong_stepwise_note_over_weak_overtone() -> None:
    # A loud, sustained, stepwise melody note (E4, vel 100, 1.0 s, following
    # a D4) must beat a quiet, brief +12 leaked overtone (E5, vel 40, 0.1 s)
    # inside the same 50 ms onset cluster.
    notes = [
        pretty_midi.Note(velocity=90, pitch=62, start=0.0, end=0.5),
        pretty_midi.Note(velocity=100, pitch=64, start=0.5, end=1.5),
        pretty_midi.Note(velocity=40, pitch=76, start=0.51, end=0.61),
    ]
    melody = _extract_lead_melody(notes, [], 0.05)
    assert [n.pitch for n in melody] == [62, 64]


def test_lead_scoring_keeps_loud_short_high_note_over_long_soft_bass() -> None:
    # The overtone penalty requires the lower candidate to be BOTH stronger
    # AND longer: a loud, shorter real high melody note (vel 100, 0.25 s)
    # still beats a softer, longer bass fundamental an octave below (vel 65,
    # 1.0 s), because ringing bass accompaniment is naturally longer than
    # legitimate high melody notes.
    notes = [
        pretty_midi.Note(velocity=90, pitch=62, start=0.0, end=0.5),
        pretty_midi.Note(velocity=65, pitch=64, start=0.5, end=1.5),
        pretty_midi.Note(velocity=100, pitch=76, start=0.5, end=0.75),
    ]
    melody = _extract_lead_melody(notes, [], 0.05)
    assert [n.pitch for n in melody] == [62, 76]


def test_lead_scoring_keeps_sustained_loud_high_melody_note() -> None:
    # A genuinely strong high melody note (loud AND long) wins its cluster
    # over a weak brief lower note even without a continuity bonus.
    notes = [
        pretty_midi.Note(velocity=90, pitch=62, start=0.0, end=0.5),
        pretty_midi.Note(velocity=50, pitch=64, start=0.5, end=0.6),
        pretty_midi.Note(velocity=100, pitch=76, start=0.5, end=1.5),
    ]
    melody = _extract_lead_melody(notes, [], 0.05)
    assert [n.pitch for n in melody] == [62, 76]


def test_lead_scoring_velocity_is_ratio_normalized_not_min_max() -> None:
    # vel 100 vs 98 must not stretch into a full 1.0-vs-0.0 difference: with
    # ratio normalization the near-equal velocities keep both scores close,
    # so the sustained stepwise note beats the brief octave jump.
    notes = [
        pretty_midi.Note(velocity=90, pitch=62, start=0.0, end=0.5),
        pretty_midi.Note(velocity=100, pitch=64, start=0.5, end=1.5),
        pretty_midi.Note(velocity=98, pitch=76, start=0.5, end=0.6),
    ]
    melody = _extract_lead_melody(notes, [], 0.05)
    assert [n.pitch for n in melody] == [62, 64]


def test_lead_single_note_enforcement_uses_pre_clip_durations() -> None:
    # Two onsets 30 ms apart with a narrow 20 ms cluster window survive the
    # pre-quantization lead extraction, then snap onto the same 16th grid
    # slot at 90 BPM. The weak, brief +12 spike must lose to the loud,
    # sustained, stepwise melody note even though the overtone has the
    # higher pitch -- the enforcement pass compares real pre-clip durations.
    pm = pretty_midi.PrettyMIDI(initial_tempo=90, resolution=480)
    inst = pretty_midi.Instrument(program=25)
    inst.notes.append(pretty_midi.Note(velocity=100, pitch=64, start=0.0, end=0.5))
    inst.notes.append(pretty_midi.Note(velocity=40, pitch=76, start=0.03, end=0.11))
    pm.instruments.append(inst)
    result = _convert_and_validate(
        pm, use_tuttut=False, mode="lead", bpm=90, lead_cluster_window_s=0.02
    )
    assert any("quantized onto the same grid slot" in w for w in result.warnings)
    body = result.alphatex.split(".\n", 1)[1]
    assert "(" not in body  # never a chord
    assert "0.1" in body  # E4 melody (fret 0 string 1) survives
    assert "12.1" not in body  # the leaked E5 overtone (fret 12) loses


# --- Step 3.4: +24 double-octave overtone suppression -------------------------


def test_weak_plus24_overtone_is_suppressed() -> None:
    midi = _midi_with_notes([(0, 1, 60, 100), (0.0003, 1, 84, 70)])
    result = _convert_and_validate(
        midi, use_tuttut=False, overtone_filter_enabled=True
    )
    assert any("harmonic overtones" in w for w in result.warnings)


def test_strong_plus24_octave_is_kept() -> None:
    midi = _midi_with_notes([(0, 1, 60, 100), (0.0001, 1, 84, 100)])
    result = _convert_and_validate(
        midi, use_tuttut=False, overtone_filter_enabled=True
    )
    assert not any("harmonic overtones" in w for w in result.warnings)


# --- Step 3.4b: high out-of-range notes are dropped, not folded ----------------


def test_high_out_of_range_notes_are_dropped_when_enabled() -> None:
    # MIDI 98 is way above the guitar range (fret 22 = MIDI 86); on the audio
    # path it is an overtone artifact and must be dropped, not folded down.
    midi = _midi_with_notes([(0, 1, 60, 100), (1, 1, 98, 90)])
    result = _convert_and_validate(
        midi, use_tuttut=False, drop_high_out_of_range=True
    )
    assert any("above the guitar range" in w for w in result.warnings)
    assert not any("Shifted" in w for w in result.warnings)


def test_high_out_of_range_notes_are_octave_folded_by_default() -> None:
    # Clean MIDI uploads (default) keep the historical octave folding.
    midi = _midi_with_notes([(0, 1, 60, 100), (1, 1, 98, 90)])
    result = _convert_and_validate(midi, use_tuttut=False)
    assert any("Shifted" in w for w in result.warnings)
    assert not any("above the guitar range" in w for w in result.warnings)


def test_bass_notes_below_range_are_still_octave_folded_up() -> None:
    midi = _midi_with_notes([(0, 1, 36, 100), (1, 1, 60, 90)])
    result = _convert_and_validate(
        midi, use_tuttut=False, drop_high_out_of_range=True
    )
    assert any("Shifted" in w for w in result.warnings)


# --- Step 3.4c: audio-path upper fret ceiling (MAX_GUITAR_FRET_AUDIO) ----------


def test_audio_fret_ceiling_drops_high_fret_ghost_notes() -> None:
    # MIDI 79 = fret 15 on the high E string: above the 64+12=76 ceiling.
    # MIDI 76 (fret 12, e.g. the 12th-fret position) stays playable.
    midi = _midi_with_notes([(0, 1, 76, 100), (1, 1, 79, 100)])
    result = _convert_and_validate(midi, use_tuttut=False, max_fret_audio=12)
    assert any("high-fret" in w for w in result.warnings)
    assert "12.1" in result.alphatex  # MIDI 76 = 12.1 kept
    assert "15.1" not in result.alphatex  # MIDI 79 = 15.1 dropped


def test_audio_fret_ceiling_unset_keeps_full_range() -> None:
    # Without a ceiling, fret 15 is an ordinary in-range position (0-22)
    # and nothing is dropped.
    midi = _midi_with_notes([(0, 1, 76, 100), (1, 1, 79, 100)])
    result = _convert_and_validate(midi, use_tuttut=False)
    assert not any("high-fret" in w for w in result.warnings)
    assert "15.1" in result.alphatex


# --- tuttut: runs when available, reports the reason when not ------------------


def test_tuttut_fingerings_succeed_end_to_end() -> None:
    pytest.importorskip("tuttut")
    # 22-fret tuning (MIDI 40-86) matches the converter's playable range, so
    # tuttut must not octave-fold any pitch and the alignment must succeed.
    midi = _make_midi([(0, 1, 60), (1, 1, 64), (2, 1, 67), (3, 1, 86)])
    result = _convert_and_validate(midi, use_tuttut=True)
    assert not any("tuttut fingering optimization unavailable" in w for w in result.warnings)


def test_tuttut_partial_mismatch_falls_back_per_event(monkeypatch) -> None:
    # tuttut re-voices 1 of 3 events (its fretboard tuning cannot cover a
    # pitch): the aligned events must keep tuttut's fingerings and only the
    # re-voiced event must fall back to the deterministic fret-distance one.
    pytest.importorskip("tuttut")

    class FakeTab:
        """Stands in for tuttut.logic.tab.Tab with one re-voiced event."""

        def __init__(self, name, tuning, midi):
            self.tab = {
                "measures": [
                    {
                        "events": [
                            # Event 0 (C4): tuttut's voicing at fret 8,
                            # string 1 (NOT its first-position 1.2).
                            {"notes": [
                                {"degree": "C", "octave": 4, "string": 0, "fret": 8}
                            ]},
                            # Event 1 (E4) re-voiced to C5: pitch mismatch.
                            {"notes": [
                                {"degree": "C", "octave": 5, "string": 0, "fret": 8}
                            ]},
                            # Event 2 (G4): tuttut's voicing at fret 8,
                            # string 2 (NOT its first-position 3.1).
                            {"notes": [
                                {"degree": "G", "octave": 4, "string": 1, "fret": 8}
                            ]},
                        ]
                    }
                ]
            }

    monkeypatch.setattr("tuttut.logic.tab.Tab", FakeTab)
    midi = _make_midi([(0, 1, 60), (1, 1, 64), (2, 1, 67)], bpm=90)
    result = _convert_and_validate(midi, use_tuttut=True)
    # Aligned events keep tuttut's fingerings...
    assert "8.1.4" in result.alphatex  # C4 at tuttut's fret 8 string 1
    assert "8.2.4" in result.alphatex  # G4 at tuttut's fret 8 string 2
    assert "1.2.4" not in result.alphatex  # not the first-position C4
    # ...and only the re-voiced event falls back (E4 = open string 1).
    assert "0.1.4" in result.alphatex
    # No global fallback for a single mismatch...
    assert not any(
        "tuttut fingering optimization unavailable" in w for w in result.warnings
    )
    # ...just the concise per-event fallback summary.
    assert any(
        "tuttut re-voiced 1 of 3 events" in w
        and "deterministic fret-distance fallback" in w
        for w in result.warnings
    )


def test_tuttut_failure_reason_is_reported(monkeypatch) -> None:
    # Make the tuttut import fail and check the exact reason surfaces in the
    # fallback warning instead of being silently swallowed.
    monkeypatch.setitem(__import__("sys").modules, "tuttut.logic.tab", None)
    fingerings, reason = _tuttut_fingerings([], 90, 4)
    assert fingerings is None
    assert reason is not None
    assert "tuttut could not be imported" in reason


# --- Step 3.6: audio beat-synchronous quantization ----------------------------


def _midi_with_second_times(
    spec: list[tuple[float, float, int]],
) -> pretty_midi.PrettyMIDI:
    """Build a PrettyMIDI from absolute ``(start_s, end_s, pitch)`` tuples."""
    pm = pretty_midi.PrettyMIDI(initial_tempo=120, resolution=480)
    inst = pretty_midi.Instrument(program=25)
    for start, end, pitch in spec:
        inst.notes.append(
            pretty_midi.Note(velocity=100, pitch=pitch, start=start, end=end)
        )
    pm.instruments.append(inst)
    return pm


def _piano_note_durations(alphatex: str) -> list[str]:
    """Duration suffixes of the pitched (piano) note tokens in the body."""
    body = alphatex.split(".\n", 1)[1]
    return re.findall(r"[a-g]#?\d+\.(\d+)", body)


def test_sanitize_beat_times_unit_semantics() -> None:
    assert _sanitize_beat_times(None) is None
    assert _sanitize_beat_times([0.0, 0.5, 1.0]) is None  # fewer than 4 beats
    assert _sanitize_beat_times([0.0, 0.5, 1.0, 1.5]) is None  # span under 2 s
    assert _sanitize_beat_times([0.0, 1.0, 2.0, 3.0]) == [0.0, 1.0, 2.0, 3.0]
    assert _sanitize_beat_times((1.0, 2.0, 3.0, 4.0)) == [1.0, 2.0, 3.0, 4.0]
    # Non-increasing and non-finite entries are dropped, not fatal.
    assert _sanitize_beat_times([0.0, 1.0, 0.5, 2.0, 3.0]) == [0.0, 1.0, 2.0, 3.0]
    assert _sanitize_beat_times([0.0, float("nan"), 1.0, 2.0, 3.0]) == [
        0.0, 1.0, 2.0, 3.0,
    ]
    assert _sanitize_beat_times([float("inf"), 1.0, 2.0, 3.0, 4.0]) == [
        1.0, 2.0, 3.0, 4.0,
    ]


def test_thin_and_subdivide_beats_unit_semantics() -> None:
    beats = [0.0, 1.0, 2.0, 3.0, 4.0, 5.0]
    assert _thin_beats(beats) == [0.0, 2.0, 4.0]  # parity 0 keeps beat 0
    assert _thin_beats(beats, parity=1) == [1.0, 3.0, 5.0]
    assert _subdivide_beats([0.0, 1.0, 2.0]) == [0.0, 0.5, 1.0, 1.5, 2.0]


def test_make_beat_mapper_interpolates_linearly() -> None:
    mapper = _make_beat_mapper([0.0, 1.0, 2.0, 3.0])
    assert mapper(0.5) == pytest.approx(0.5)
    assert mapper(2.25) == pytest.approx(2.25)
    assert mapper(3.0) == pytest.approx(3.0)
    # Median-period extrapolation on both ends of the detected span.
    assert mapper(-1.0) == pytest.approx(-1.0)
    assert mapper(4.5) == pytest.approx(4.5)

    # Irregular beats: interpolation follows the local interval.
    mapper = _make_beat_mapper([0.0, 0.8, 2.0, 3.0])
    assert mapper(0.4) == pytest.approx(0.5)  # first interval 0.8 s
    assert mapper(1.4) == pytest.approx(1.5)  # second interval 1.2 s
    assert mapper(2.5) == pytest.approx(2.5)  # third interval 1.0 s
    # Extrapolation uses the MEDIAN period (1.0 s), not the first interval
    # (0.8 s), so pickup notes before beat_times[0] keep sane spacing.
    assert mapper(-0.5) == pytest.approx(-0.5)


def test_make_beat_mapper_extrapolation_ignores_outlier_first_interval() -> None:
    # The first interval (0.1 s, a pickup rush) is an outlier; the median
    # period is statistics.median([0.1, 0.9, 1.0, 1.0]) = 0.95 s.
    mapper = _make_beat_mapper([0.0, 0.1, 1.0, 2.0, 3.0])
    assert mapper(-0.95) == pytest.approx(-1.0)
    assert mapper(-0.1) == pytest.approx(-0.1 / 0.95)


def test_reconcile_beats_guard_fallbacks() -> None:
    # Degenerate grid -> fixed-grid fallback note.
    beats, bpm, note = _reconcile_beats([0.0, 1.0, 2.0], 120, 55, 160)
    assert beats is None and bpm is None
    assert "fewer than 4 beats" in note

    # Active dynamic tempo outside 20-400 BPM -> fixed-grid fallback
    # (detected ~1000 BPM "matches" manual 900 at 1x but is unusable).
    fast = [0.06 * i for i in range(40)]
    beats, bpm, note = _reconcile_beats(fast, 900, 55, 160)
    assert beats is None and bpm is None
    assert "20-400" in note

    # Folding that lands below 20 BPM -> fixed-grid fallback (~4.6 BPM,
    # two doublings only reach ~18.5 BPM).
    slow = [0.0, 13.0, 26.0, 39.0]
    beats, bpm, note = _reconcile_beats(slow, None, 55, 160)
    assert beats is None and bpm is None
    assert "20-400" in note


def test_rubato_drift_snaps_to_dynamic_beat_grid() -> None:
    # Ten notes over a steadily drifting tempo (beat period 0.52 -> 0.92 s):
    # the dynamic grid absorbs the rubato (every note is a beat-aligned
    # quarter), while the fixed 90 BPM grid smears the onsets across 16th
    # offsets and varying durations.
    n = 10
    times = [0.5 * i + 0.02 * i * i for i in range(n + 2)]  # 12 audio beats
    pitches = (60, 62, 64, 65, 67, 69, 71, 72, 74, 76)
    spec = [
        (times[i], times[i] + 0.9 * (times[i + 1] - times[i]), pitches[i])
        for i in range(n)
    ]
    midi = _midi_with_second_times(spec)

    dynamic = _convert_and_validate(midi, bpm=90, instrument="piano", beat_times=times)
    assert "\\tempo 90" in dynamic.alphatex  # manual BPM wins the header (1x)
    assert any("matched the detected audio tempo" in w for w in dynamic.warnings)
    durations = _piano_note_durations(dynamic.alphatex)
    assert len(durations) == 10
    assert set(durations) == {"4"}  # every note a beat-aligned quarter

    fixed = _convert_and_validate(midi, bpm=90, instrument="piano")
    fixed_durations = _piano_note_durations(fixed.alphatex)
    assert set(fixed_durations) != {"4"}  # rubato smears the fixed grid


def test_dynamic_grid_double_time_is_thinned_to_manual_bpm() -> None:
    # Detected ~120 BPM with a manual 60 BPM (~2x): the grid is thinned to
    # every other beat, and the tempo header keeps the exact manual 60 BPM.
    beats = [0.5 * i for i in range(12)]
    spec = [(1.0 * i, 1.0 * i + 0.9, 60 + i) for i in range(4)]
    midi = _midi_with_second_times(spec)
    result = _convert_and_validate(midi, bpm=60, instrument="piano", beat_times=beats)
    assert "\\tempo 60" in result.alphatex
    warning = next(w for w in result.warnings if "thinned" in w)
    assert "twice" in warning and "~120 BPM" in warning and "manual 60 BPM" in warning
    assert set(_piano_note_durations(result.alphatex)) == {"4"}


def test_dynamic_grid_half_time_is_subdivided_to_manual_bpm() -> None:
    # Detected ~60 BPM with a manual 120 BPM (~0.5x): the grid is subdivided
    # at beat midpoints, and the tempo header keeps the exact manual 120 BPM.
    beats = [1.0 * i for i in range(8)]
    spec = [(0.5 * i, 0.5 * i + 0.45, 60 + i) for i in range(8)]
    midi = _midi_with_second_times(spec)
    result = _convert_and_validate(midi, bpm=120, instrument="piano", beat_times=beats)
    assert "\\tempo 120" in result.alphatex
    warning = next(w for w in result.warnings if "subdivided" in w)
    assert "half" in warning and "~60 BPM" in warning and "manual 120 BPM" in warning
    assert set(_piano_note_durations(result.alphatex)) == {"4"}


def test_dynamic_grid_matching_manual_bpm_keeps_grid_and_header() -> None:
    # ~1x: the audio beat grid is kept as-is and the header uses the manual
    # BPM, with a warning that the manual BPM matched the detected tempo.
    beats = [0.5 * i for i in range(10)]
    spec = [(0.5 * i, 0.5 * i + 0.45, 60 + i) for i in range(4)]
    midi = _midi_with_second_times(spec)
    result = _convert_and_validate(midi, bpm=120, instrument="piano", beat_times=beats)
    assert "\\tempo 120" in result.alphatex
    assert any("matched the detected audio tempo" in w for w in result.warnings)
    assert set(_piano_note_durations(result.alphatex)) == {"4"}


def test_unrelated_manual_bpm_falls_back_to_fixed_grid() -> None:
    # Detected ~143 BPM vs a manual 100 BPM: neither ~0.5x/1x/2x, so the
    # dynamic grid is dropped and the fixed 100 BPM grid is used instead.
    beats = [0.42 * i for i in range(12)]
    spec = [(0.42 * i, 0.42 * i + 0.38, 60 + i) for i in range(4)]
    midi = _midi_with_second_times(spec)
    result = _convert_and_validate(midi, bpm=100, instrument="piano", beat_times=beats)
    assert "\\tempo 100" in result.alphatex
    assert any("unrelated" in w for w in result.warnings)


def test_dynamic_grid_folds_without_manual_bpm() -> None:
    # Slow detected grid (~30 BPM): folding subdivides the beats up to ~60
    # BPM and the header is the rounded median of the ACTIVE (folded) grid.
    slow_beats = [2.0 * i for i in range(6)]
    spec = [(2.0 * i, 2.0 * i + 0.9, 60 + i) for i in range(4)]
    midi = _midi_with_second_times(spec)
    result = _convert_and_validate(midi, instrument="piano", beat_times=slow_beats)
    assert "\\tempo 60" in result.alphatex
    assert any("folded from ~30 BPM" in w for w in result.warnings)
    assert set(_piano_note_durations(result.alphatex)) == {"4"}

    # Fast detected grid (~240 BPM): folding thins the beats down to ~120.
    fast_beats = [0.25 * i for i in range(24)]
    spec = [(0.5 * i, 0.5 * i + 0.45, 60 + i) for i in range(4)]
    midi = _midi_with_second_times(spec)
    result = _convert_and_validate(midi, instrument="piano", beat_times=fast_beats)
    assert "\\tempo 120" in result.alphatex
    assert any("folded from ~240 BPM" in w for w in result.warnings)


def test_dynamic_grid_with_too_few_beats_falls_back_to_fixed() -> None:
    spec = [(0.6 * i, 0.6 * i + 0.5, 60 + i) for i in range(5)]
    midi = _midi_with_second_times(spec)
    result = _convert_and_validate(
        midi, bpm=100, instrument="piano", beat_times=[0.0, 1.0, 2.0]
    )
    assert "\\tempo 100" in result.alphatex
    assert any("fewer than 4 beats" in w for w in result.warnings)
    # Without beat_times the converter reports no dynamic-grid warnings.
    plain = _convert_and_validate(midi, bpm=100, instrument="piano")
    assert not any("fewer than 4 beats" in w for w in plain.warnings)


def test_notes_before_first_beat_shift_instead_of_piling_onto_beat_one() -> None:
    # librosa rarely places beat_times[0] at 0.0 s: two pickup notes at
    # 0.25 s and 0.75 s sit BEFORE beat_times[0] = 1.0 s and extrapolate to
    # negative beat positions. The dynamic grid must shift cleanly by whole
    # beats (preserving relative slot spacing) instead of clamping both
    # negative slots to 0, which would crush the pickups into one chord on
    # beat 1.
    beats = [1.0, 2.0, 3.0, 4.0]  # 60 BPM, first detected beat at t = 1 s
    spec = [
        (0.25, 0.45, 60),  # pickup A
        (0.75, 0.95, 62),  # pickup B
        (1.0, 1.9, 64),
        (2.0, 2.9, 65),
        (3.0, 3.9, 67),
    ]
    midi = _midi_with_second_times(spec)
    result = _convert_and_validate(midi, instrument="piano", beat_times=beats)
    assert "\\tempo 60" in result.alphatex
    body = result.alphatex.split(".\n", 1)[1]
    assert "(" not in body  # pickups were NOT crushed onto one slot
    # The grid shifted one beat forward: a 16th rest, then the two pickups
    # as separate 16th notes, then beat-aligned quarters.
    assert body.startswith("r.16")
    assert "c4.16" in body and "d4.16" in body
    assert "e4.4" in body and "f4.4" in body and "g4.4" in body
    assert len(re.findall(r"[a-g]#?\d+\.\d+", body)) == 5


def test_lead_mode_pre_clip_durations_survive_dynamic_grid() -> None:
    # Consistent units for start/end/lead durations after beat mapping:
    # _enforce_single_note (which runs BEFORE _clip_notes_at_next_onset)
    # still compares real pre-clip durations, so the loud, sustained E4
    # melody beats the weak, brief E5 overtone even when both snap onto the
    # same slot of the dynamic grid.
    pm = pretty_midi.PrettyMIDI(initial_tempo=120, resolution=480)
    inst = pretty_midi.Instrument(program=25)
    inst.notes.append(pretty_midi.Note(velocity=100, pitch=64, start=0.03, end=0.5))
    inst.notes.append(pretty_midi.Note(velocity=40, pitch=76, start=0.06, end=0.14))
    pm.instruments.append(inst)
    beats = [0.5 * i for i in range(8)]
    result = _convert_and_validate(
        pm,
        use_tuttut=False,
        mode="lead",
        lead_cluster_window_s=0.02,
        beat_times=beats,
    )
    assert any("quantized onto the same grid slot" in w for w in result.warnings)
    body = result.alphatex.split(".\n", 1)[1]
    assert "(" not in body  # never a chord
    assert "0.1" in body  # E4 (fret 0, string 1) wins
    assert "12.1" not in body  # the E5 overtone (fret 12) loses


def test_dynamic_grid_tiny_notes_get_minimum_one_unit_duration() -> None:
    # Strong rubato can map a note's end within half a grid unit of its
    # start: the zero/negative-duration guard keeps it audible at exactly
    # one grid unit (a 16th) instead of collapsing.
    pm = pretty_midi.PrettyMIDI(initial_tempo=120, resolution=480)
    inst = pretty_midi.Instrument(program=25)
    inst.notes.append(pretty_midi.Note(velocity=100, pitch=60, start=0.0, end=0.04))
    pm.instruments.append(inst)
    beats = [0.5 * i for i in range(8)]
    result = _convert_and_validate(
        pm, use_tuttut=False, min_note_duration_s=0.0, beat_times=beats
    )
    assert "1.2.16" in result.alphatex  # C4 = fret 1 string 2, one 16th


# --- Step 3.7: post-fingering playability guard (audio path) -------------------


def test_tuttut_entry_playable_unit_semantics() -> None:
    from app.services.midi_to_alphatex import (
        _min_available_fret,
        _tuttut_entry_playable,
    )

    # Low-position voicings pass (including a note at its lowest fret, E5).
    assert _tuttut_entry_playable({64: (1, 0), 59: (2, 0)}, 12, 5)
    assert _tuttut_entry_playable({76: (1, 12)}, 12, 5)
    # Frets above the audio ceiling are rejected (21.3 / 21.5 bar-31 case:
    # both MIDI pitches are <= 76, but the CHOSEN frets are not).
    assert not _tuttut_entry_playable({76: (3, 21), 66: (5, 21)}, 12, 5)
    # A 6-fret non-open span is rejected (10.2 + 4.3 bar-5 case).
    assert not _tuttut_entry_playable({69: (2, 10), 59: (3, 4)}, 12, 5)
    # A "stuck hand" is rejected: 7.4 5.5 5.6 instead of 2.3 0.4 0.5
    # (each fret is far above the lowest available position).
    assert not _tuttut_entry_playable({57: (4, 7), 50: (5, 5), 45: (6, 5)}, 12, 5)
    assert _min_available_fret(76) == 12
    assert _min_available_fret(66) == 2
    assert _min_available_fret(57) == 2
    assert _min_available_fret(50) == 0


def test_tuttut_entry_playable_compact_grip_up_the_neck_is_accepted() -> None:
    from app.services.midi_to_alphatex import _min_available_fret, _tuttut_entry_playable

    # Bars 7/32/49 repro: (9.1 7.4) = C#5 + A3. C#5's lowest available fret
    # IS 9 (no <= 12-fret option on any lower string: string 2 needs fret
    # 14), so the hand legitimately sits at frets 7-9; the compact 2-fret
    # grip anchored at C#5's minimum must be ACCEPTED -- rejecting it made
    # the first-position fallback pick the impossible (9.1 2.3) 7-fret
    # stretch.
    assert _min_available_fret(73) == 9
    assert _tuttut_entry_playable({73: (1, 9), 57: (4, 7)}, 12, 5)
    # (7.4 5.5 5.6) is also a compact shape (span 2) with two+ fretted
    # notes, but NO fretted note is near its own minimum (all sit 5 frets
    # above it) -- still a stuck hand, still rejected.
    assert not _tuttut_entry_playable({57: (4, 7), 50: (5, 5), 45: (6, 5)}, 12, 5)
    # (0.1 7.4): an open string (0.1) cannot anchor the exemption -- the
    # single fretted note 7.4 sits 5 frets above 2.3, so it is rejected.
    assert not _tuttut_entry_playable({64: (1, 0), 57: (4, 7)}, 12, 5)
    # The exemption needs an anchor: a compact shape with no anchored note
    # that jumps more than 4 frets is rejected (span 2, both notes 5+ frets
    # above their minima on thicker-string placements).
    assert not _tuttut_entry_playable({69: (2, 10), 66: (3, 9)}, 12, 5)


def test_tuttut_compact_grip_up_the_neck_is_kept(monkeypatch) -> None:
    # End-to-end version of the same repro: tuttut assigns (9.1 7.4) for a
    # C#5 + A3 chord whose pitches (73/57) both pass the MAX_GUITAR_FRET_
    # AUDIO=12 ceiling; the post-fingering guard must keep the grip instead
    # of falling back to the wider first-position (9.1 2.3) shape.
    pytest.importorskip("tuttut")

    class FakeTab:
        def __init__(self, name, tuning, midi):
            self.tab = {
                "measures": [
                    {
                        "events": [
                            {
                                "notes": [
                                    {"degree": "C#", "octave": 5, "string": 0, "fret": 9},
                                    {"degree": "A", "octave": 3, "string": 3, "fret": 7},
                                ]
                            }
                        ]
                    }
                ]
            }

    monkeypatch.setattr("tuttut.logic.tab.Tab", FakeTab)
    midi = _midi_with_notes([(0, 1, 73, 100), (0, 1, 57, 100)], bpm=90)
    result = _convert_and_validate(midi, use_tuttut=True, max_fret_audio=12)
    assert "(9.1 7.4).4" in result.alphatex  # tuttut's compact grip kept
    assert "2.3" not in result.alphatex  # no wider first-position fallback
    assert not any("post-fingering" in w for w in result.warnings)


def test_tuttut_high_fret_voicing_rejected_by_post_fingering_guard(
    monkeypatch,
) -> None:
    # Bar-31-style chord: MIDI 64/59 (open strings) plus E5 (76) and F#4 (66)
    # whose MIDI pitches all pass the MAX_GUITAR_FRET_AUDIO=12 ceiling, but
    # tuttut places both at fret 21 (21.3 / 21.5). The post-fingering guard
    # must reject the voicing so the event falls back to frets <= 12.
    pytest.importorskip("tuttut")

    class FakeTab:
        def __init__(self, name, tuning, midi):
            self.tab = {
                "measures": [
                    {
                        "events": [
                            {
                                "notes": [
                                    {"degree": "E", "octave": 4, "string": 0, "fret": 0},
                                    {"degree": "B", "octave": 3, "string": 1, "fret": 0},
                                    {"degree": "E", "octave": 5, "string": 2, "fret": 21},
                                    {"degree": "F#", "octave": 4, "string": 4, "fret": 21},
                                ]
                            }
                        ]
                    }
                ]
            }

    monkeypatch.setattr("tuttut.logic.tab.Tab", FakeTab)
    midi = _midi_with_notes(
        [(0, 1, 64, 100), (0, 1, 59, 100), (0, 1, 76, 100), (0, 1, 66, 100)],
        bpm=90,
    )
    result = _convert_and_validate(midi, use_tuttut=True, max_fret_audio=12)
    assert "21.3" not in result.alphatex
    assert "21.5" not in result.alphatex
    # Chord notes render as "fret.string" and single notes as
    # "fret.string.duration"; both expose the chosen fret first.
    frets = [
        int(tok.split(".")[0])
        for tok in re.findall(r"\d+\.\d+", result.alphatex.split(".\n", 1)[1])
    ]
    assert frets and all(f <= 12 for f in frets)
    assert any("post-fingering playability guard" in w for w in result.warnings)
    assert any("deterministic fret-distance fallback" in w for w in result.warnings)


def test_tuttut_wide_span_voicing_rejected_by_post_fingering_guard(
    monkeypatch,
) -> None:
    # Bar-5-style chord: 10.2 (A4, fret 10 string 2) + 4.3 (B3, fret 4
    # string 3) -- a 6-fret non-open stretch whose MIDI pitches and frets
    # both pass the ceiling. The post-fingering guard must reject it and
    # fall back to the playable low-position shape (5.1 + 0.2).
    pytest.importorskip("tuttut")

    class FakeTab:
        def __init__(self, name, tuning, midi):
            self.tab = {
                "measures": [
                    {
                        "events": [
                            {
                                "notes": [
                                    {"degree": "A", "octave": 4, "string": 1, "fret": 10},
                                    {"degree": "B", "octave": 3, "string": 2, "fret": 4},
                                ]
                            }
                        ]
                    }
                ]
            }

    monkeypatch.setattr("tuttut.logic.tab.Tab", FakeTab)
    midi = _midi_with_notes([(0, 1, 69, 100), (0, 1, 59, 100)], bpm=90)
    result = _convert_and_validate(midi, use_tuttut=True, max_fret_audio=12)
    assert "10.2" not in result.alphatex
    assert "4.3" not in result.alphatex
    assert "5.1" in result.alphatex  # A4 at fret 5, string 1
    assert "0.2" in result.alphatex  # B3 open, string 2
    assert any("post-fingering playability guard" in w for w in result.warnings)


def test_tuttut_post_fingering_guard_skipped_for_direct_midi_uploads(
    monkeypatch,
) -> None:
    # Without max_fret_audio (clean MIDI uploads) the guard is OFF: a
    # fret-10 voicing from tuttut is kept unchanged.
    pytest.importorskip("tuttut")

    class FakeTab:
        def __init__(self, name, tuning, midi):
            self.tab = {
                "measures": [
                    {
                        "events": [
                            {
                                "notes": [
                                    {"degree": "A", "octave": 4, "string": 1, "fret": 10},
                                    {"degree": "B", "octave": 3, "string": 2, "fret": 4},
                                ]
                            }
                        ]
                    }
                ]
            }

    monkeypatch.setattr("tuttut.logic.tab.Tab", FakeTab)
    midi = _midi_with_notes([(0, 1, 69, 100), (0, 1, 59, 100)], bpm=90)
    result = _convert_and_validate(midi, use_tuttut=True)
    assert "10.2" in result.alphatex  # kept byte-for-byte
    assert not any("post-fingering" in w for w in result.warnings)


# --- Step 3.7: carried-tie cap & pure-tie coalescing (audio path) ---------------


def _tie_wall_midi() -> pretty_midi.PrettyMIDI:
    """Five long ringing sustains (open strings 2-6) + 8th-note melody.

    Without the carried-tie cap this is the bar-21 repro: the sustains hog
    strings 2-6 across every melody onset and emit 5-string pure-tie
    blocks like ``(-.2 -.3 -.4 -.5 -.6).8``.
    """
    spb = 60.0 / 90
    pm = pretty_midi.PrettyMIDI(initial_tempo=90, resolution=480)
    inst = pretty_midi.Instrument(program=25)
    for pitch in (59, 55, 50, 45, 40):  # open strings 2-6, held 4 beats
        inst.notes.append(
            pretty_midi.Note(velocity=90, pitch=pitch, start=0.0, end=4 * spb)
        )
    for i, pitch in enumerate((64, 65, 67, 69, 71, 72, 74)):
        t = (i + 1) * 0.5 * spb  # every 8th note
        inst.notes.append(
            pretty_midi.Note(velocity=100, pitch=pitch, start=t, end=t + 0.4 * spb)
        )
    pm.instruments.append(inst)
    return pm


def test_audio_path_carried_ties_are_capped_and_score_stays_valid() -> None:
    result = _convert_and_validate(
        _tie_wall_midi(), use_tuttut=False, drop_high_out_of_range=True
    )
    body = result.alphatex.split(".\n", 1)[1]
    # No 5-string pure-tie wall: every chord carries at most 3 ties.
    assert "(-.2 -.3 -.4 -.5 -.6)" not in result.alphatex
    for group in _chord_groups(result.alphatex):
        ties = [tok for tok in group if tok.startswith("-.")]
        assert len(ties) <= 3, f"tie wall in {group}"
    assert any("Decluttered" in w for w in result.warnings)
    # Exact 4/4 bar totals: one full measure, no rests, no padding.
    assert result.alphatex.count("|") == 0
    assert "r." not in body
    assert not any("padded" in w for w in result.warnings)


def test_carried_tie_cap_is_audio_path_only() -> None:
    # Direct .mid uploads (drop_high_out_of_range=False) keep the historical
    # unlimited-tie behavior: the 5-tie chords are still emitted unchanged.
    result = _convert_and_validate(_tie_wall_midi(), use_tuttut=False)
    groups = _chord_groups(result.alphatex)
    assert any(sum(1 for tok in g if tok.startswith("-.")) > 3 for g in groups)
    assert not any("Decluttered" in w for w in result.warnings)


def test_identical_pure_tie_beats_coalesce_into_longer_duration() -> None:
    # A 13-unit pure-tie span splits into 8+4+1 units (13 is not a single
    # representable duration); the first two parts coalesce into one
    # dotted-half tie beat (12 units) so the chord's duration extends
    # cleanly. The 16th tail and barline splits stay intact.
    spb = 60.0 / 90
    pm = pretty_midi.PrettyMIDI(initial_tempo=90, resolution=480)
    inst = pretty_midi.Instrument(program=25)
    # Bass E2 rings the whole measure; melody notes end at units 2 and 15,
    # creating the 13-unit pure-tie stretch between them.
    inst.notes.append(pretty_midi.Note(velocity=90, pitch=40, start=0.0, end=4 * spb))
    inst.notes.append(pretty_midi.Note(velocity=100, pitch=64, start=0.0, end=0.5 * spb))
    inst.notes.append(pretty_midi.Note(velocity=100, pitch=62, start=0.0, end=3.75 * spb))
    pm.instruments.append(inst)
    result = _convert_and_validate(pm, use_tuttut=False, drop_high_out_of_range=True)
    assert "(-.2 -.6).2{d}" in result.alphatex  # coalesced dotted-half tie beat
    # Only two parenthesized tie beats remain (12 + 1 units), not 8+4+1.
    assert result.alphatex.count("(-.2 -.6)") == 2
    assert "(-.2 -.6).16" in result.alphatex  # the 16th-note tail survives
    body = result.alphatex.split(".\n", 1)[1]
    assert "r." not in body
    assert result.alphatex.count("|") == 0
    assert not any("padded" in w for w in result.warnings)


# --- Step 3.7b: strict collision re-fingering & barline tie cap (audio path) ---


def _collision_midi(
    held: tuple[int, float, float],
    new_notes: list[tuple[int, float, float, int]],
) -> pretty_midi.PrettyMIDI:
    """One held (pitch, start_beat, end_beat) note plus new struck notes."""
    spb = 60.0 / 90
    pm = pretty_midi.PrettyMIDI(initial_tempo=90, resolution=480)
    inst = pretty_midi.Instrument(program=25)
    pitch, start, end = held
    inst.notes.append(
        pretty_midi.Note(velocity=90, pitch=pitch, start=start * spb, end=end * spb)
    )
    for pitch, start, end, vel in new_notes:
        inst.notes.append(
            pretty_midi.Note(velocity=vel, pitch=pitch, start=start * spb, end=end * spb)
        )
    pm.instruments.append(inst)
    return pm


def test_audio_jump5_collision_terminates_tie_instead_of_refingering() -> None:
    # Bar-5/30 blind spot: -.1 held on string 1, so the new A4 (natural
    # 5.1) was re-fingered to 10.2 -- a jump of exactly 5, which passed the
    # relaxed > 5 guard. On the audio path (max_fret_audio set) the tie is
    # terminated and the note keeps its natural 5.1.
    midi = _collision_midi((64, 0.0, 3.0), [(69, 1.0, 2.0, 100)])
    result = _convert_and_validate(midi, use_tuttut=False, max_fret_audio=12)
    assert "10.2" not in result.alphatex
    assert "5.1.4" in result.alphatex  # natural position kept
    assert "-.1" not in result.alphatex  # the blocking tie was terminated
    assert any("more than 4 frets" in w for w in result.warnings)
    assert not any("Re-fingered" in w for w in result.warnings)
    # Direct .mid uploads keep the historical relaxed re-fingering.
    plain = _convert_and_validate(midi, use_tuttut=False)
    assert "10.2" in plain.alphatex
    assert any("Re-fingered 1 notes" in w for w in plain.warnings)


def test_audio_span_breaking_collision_terminates_tie_instead_of_refingering() -> None:
    # Bar-6/7 blind spot: -.2 held on string 2, so the new B3 (natural
    # 0.2) was re-fingered to 4.3 (a legal jump of 4) right alongside the
    # newly struck 12.1 -- an 8-fret non-open span. On the audio path the
    # tie is terminated and the beat keeps its playable low shape.
    midi = _collision_midi(
        (62, 0.0, 3.0), [(76, 1.0, 2.0, 100), (59, 1.0, 2.0, 95)]
    )
    result = _convert_and_validate(midi, use_tuttut=False, max_fret_audio=12)
    assert "4.3" not in result.alphatex
    assert "(12.1 0.2).4" in result.alphatex  # low-position shape kept
    assert "-.2" not in result.alphatex  # the blocking tie was terminated
    assert any("non-open span" in w for w in result.warnings)
    # Direct .mid uploads keep the historical re-fingering (4.3 next to 12.1).
    plain = _convert_and_validate(midi, use_tuttut=False)
    assert "4.3" in plain.alphatex
    assert any("Re-fingered 1 notes" in w for w in plain.warnings)


def test_audio_domino_collision_terminates_tie_instead_of_refingering() -> None:
    # Bar-21 blind spot: -.3 held on string 3 forced a domino shift
    # 2.3 -> 7.4, 0.4 -> 5.5, 0.5 -> 5.6 (each jump exactly 5). On the
    # audio path the first out-of-guard re-fingering terminates the -.3 tie
    # so all three notes keep their natural low positions (2.3 0.4 0.5).
    midi = _collision_midi(
        (55, 0.0, 3.0),
        [(57, 1.0, 2.0, 100), (50, 1.0, 2.0, 100), (45, 1.0, 2.0, 100)],
    )
    result = _convert_and_validate(midi, use_tuttut=False, max_fret_audio=12)
    for bad in ("7.4", "5.5", "5.6"):
        assert bad not in result.alphatex
    assert "(2.3 0.4 0.5).4" in result.alphatex  # natural positions kept
    assert "-.3" not in result.alphatex  # the blocking tie was terminated
    assert any("more than 4 frets" in w for w in result.warnings)
    # Direct .mid uploads keep the historical domino re-fingering.
    plain = _convert_and_validate(midi, use_tuttut=False)
    assert "(-.3 7.4 5.5 5.6).4" in plain.alphatex
    assert any("Re-fingered 3 notes" in w for w in plain.warnings)


def test_barline_pure_tie_beats_respect_carried_tie_cap() -> None:
    # Barline blind spot: the change-point tie cap only runs at note
    # starts/ends, so a 5-note chord struck just before a barline (with the
    # next change point beyond it) emitted all 5 ties on beat 1 of the new
    # bar. The same 3-tie cap (bass, highest, most recent) now applies at
    # beats starting on a barline too.
    spb = 60.0 / 90
    pm = pretty_midi.PrettyMIDI(initial_tempo=90, resolution=480)
    inst = pretty_midi.Instrument(program=25)
    for pitch in (59, 55, 50, 45, 40):  # open strings 2-6, beats 3.5 -> 5.5
        inst.notes.append(
            pretty_midi.Note(velocity=90, pitch=pitch, start=3.5 * spb, end=5.5 * spb)
        )
    pm.instruments.append(inst)
    result = _convert_and_validate(pm, use_tuttut=False, drop_high_out_of_range=True)
    # The initial strike keeps all 5 notes (only carried ties are capped)...
    assert "(0.2 0.3 0.4 0.5 0.6).8" in result.alphatex
    # ...but every beat, including beat 1 of bar 2, carries at most 3 ties.
    for group in _chord_groups(result.alphatex):
        ties = [tok for tok in group if tok.startswith("-.")]
        assert len(ties) <= 3, f"barline tie wall in {group}"
    assert "(-.2 -.3 -.4 -.5 -.6)" not in result.alphatex
    assert any("Decluttered" in w for w in result.warnings)
    assert result.alphatex.count("|") == 1  # exactly two 4/4 measures
    # Direct .mid uploads keep the historical 5-tie barline chord unchanged.
    plain = _convert_and_validate(pm, use_tuttut=False)
    assert "(-.2 -.3 -.4 -.5 -.6).4{d}" in plain.alphatex
    assert not any("Decluttered" in w for w in plain.warnings)
