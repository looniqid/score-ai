"""Unit tests for the MIDI -> alphaTex converter (Step 2).

Every test converts a synthetic PrettyMIDI and then feeds the generated
alphaTex back through the deterministic validator (round-trip check),
which is the strongest guarantee that the converter only ever emits
alphaTab-renderable output.
"""

import pretty_midi
import pytest

from app.services.alphatex_validator import validate_alphatex
from app.services.midi_to_alphatex import convert_midi_to_alphatex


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


def test_dotted_note_length_is_split_with_tie() -> None:
    midi = _make_midi([(0, 1.5, 60)])
    result = _convert_and_validate(midi)
    assert "-." in result.alphatex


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
