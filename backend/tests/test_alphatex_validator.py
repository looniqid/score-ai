"""Unit tests for the deterministic alphaTex validator (Step 2).

The valid samples mirror the exact dialect already served by
``/api/mock-score`` so converter output, validator rules, and the
alphaTab 1.9.x player stay consistent.
"""

from app.services.alphatex_validator import validate_alphatex

VALID_GUITAR_4_4 = (
    '\\title "C Major Practice Etude"\n'
    "\\tempo 90\n"
    "\\ts 4 4\n"
    "\\instrument 25\n"
    ".\n"
    "3.5.4 2.4.4 0.3.4 1.2.4 |\n"
    "0.1.4 1.2.4 0.3.4 (3.5 2.4 0.3 1.2 0.1).4"
)


def _guitar(body: str, ts: str = "4 4") -> str:
    return f'\\title "t"\n\\tempo 100\n\\ts {ts}\n\\instrument 25\n.\n{body}'


def _piano(body: str, ts: str = "4 4") -> str:
    return f'\\title "t"\n\\tempo 100\n\\ts {ts}\n\\instrument 1\n.\n{body}'


def test_mock_score_dialect_is_valid() -> None:
    result = validate_alphatex(VALID_GUITAR_4_4)
    assert result.valid, result.errors


def test_3_4_time_signature_full_measure_is_valid() -> None:
    assert validate_alphatex(_guitar("3.2.4 3.2.4 3.2.4", ts="3 4")).valid


def test_missing_required_meta_tag_is_error() -> None:
    tex = '\\title "t"\n\\tempo 100\n\\ts 4 4\n.\n3.2.4 3.2.4 3.2.4 3.2.4'
    result = validate_alphatex(tex)
    assert not result.valid
    assert any("\\instrument" in e for e in result.errors)


def test_invalid_duration_value_is_error() -> None:
    result = validate_alphatex(_guitar("3.2.3 3.2.4 3.2.4 3.2.4"))
    assert not result.valid
    assert any("invalid duration" in e for e in result.errors)


def test_underfilled_measure_is_error() -> None:
    result = validate_alphatex(_guitar("3.2.4 3.2.4"))
    assert not result.valid
    assert any("Measure 1" in e for e in result.errors)


def test_overfilled_measure_is_error() -> None:
    result = validate_alphatex(_guitar("3.2.4 3.2.4 3.2.4 3.2.4 3.2.4"))
    assert not result.valid
    assert any("Measure 1" in e for e in result.errors)


def test_fret_out_of_bounds_is_error() -> None:
    result = validate_alphatex(_guitar("23.1.4 3.2.4 3.2.4 3.2.4"))
    assert not result.valid
    assert any("fret 23 out of range" in e for e in result.errors)


def test_string_out_of_bounds_is_error() -> None:
    result = validate_alphatex(_guitar("3.7.4 3.2.4 3.2.4 3.2.4"))
    assert not result.valid
    assert any("string 7 out of range" in e for e in result.errors)


def test_fretted_note_missing_string_is_error() -> None:
    result = validate_alphatex(_guitar("3.2.4 3.2 3 3.2.4"))
    assert not result.valid
    assert any("missing a string" in e for e in result.errors)


def test_unbalanced_chord_parentheses_is_error() -> None:
    result = validate_alphatex(_guitar("(3.5 2.4 3.2.4 3.2.4"))
    assert not result.valid


def test_rest_measure_is_valid() -> None:
    assert validate_alphatex(_guitar("r.1")).valid
    assert validate_alphatex(_guitar("r.4 r.4 r.4 r.4")).valid


def test_tie_after_matching_note_is_valid() -> None:
    assert validate_alphatex(_guitar("3.2.4 -.2.4 0.1.4 1.2.4")).valid


def test_tie_as_first_beat_is_error() -> None:
    result = validate_alphatex(_guitar("-.2.4 3.2.4 3.2.4 3.2.4"))
    assert not result.valid
    assert any("first beat" in e for e in result.errors)


def test_tie_without_matching_previous_string_is_error() -> None:
    result = validate_alphatex(_guitar("3.2.4 -.5.4 0.1.4 1.2.4"))
    assert not result.valid
    assert any("no matching note" in e for e in result.errors)


def test_duration_inheritance_is_valid() -> None:
    assert validate_alphatex(_guitar("3.2.4 3.2 3.2 3.2")).valid


def test_dotted_beat_counts_in_measure_sum() -> None:
    # 1.5 (dotted quarter) + 5 x 0.5 (eighths) = 4 quarters
    assert validate_alphatex(_guitar("3.2.4{d} 3.2.8 r.8 3.2.8 r.8 r.8")).valid
    result = validate_alphatex(_guitar("3.2.4{d} 3.2.8 r.8 3.2.8"))
    assert not result.valid  # 1.5 + 3 x 0.5 = 3 != 4


def test_piano_pitched_notes_are_valid() -> None:
    assert validate_alphatex(_piano("c4.4 d4.4 e4.4 f4.4")).valid
    assert validate_alphatex(_piano("(c4 e4 g4).2 r.2")).valid


def test_sharp_and_flat_pitch_names_are_valid() -> None:
    assert validate_alphatex(_piano("f#3.4 bb3.4 c#4.4 eb4.4")).valid


def test_mixing_pitched_and_fretted_notes_is_error() -> None:
    result = validate_alphatex(_piano("c4.4 3.2.4 e4.4 f4.4"))
    assert not result.valid
    assert any("cannot mix" in e for e in result.errors)


def test_fretted_notes_with_piano_program_is_error() -> None:
    result = validate_alphatex(_piano("3.2.4 3.2.4 3.2.4 3.2.4"))
    assert not result.valid
    assert any("guitar program" in e for e in result.errors)


def test_unknown_meta_tag_is_error() -> None:
    tex = '\\title "t"\n\\tempo 100\n\\ts 4 4\n\\instrument 25\n\\foo 1\n.\n3.2.4 3.2.4 3.2.4 3.2.4'
    result = validate_alphatex(tex)
    assert not result.valid
    assert any("unrecognized meta tag" in e for e in result.errors)


def test_meta_tag_inside_body_is_error() -> None:
    tex = _guitar("3.2.4 3.2.4 3.2.4 3.2.4") + "\n\\tempo 120"
    result = validate_alphatex(tex)
    assert not result.valid
    assert any("before the '.' separator" in e for e in result.errors)


def test_empty_source_is_error() -> None:
    result = validate_alphatex("")
    assert not result.valid
    assert result.errors == ["alphaTex source is empty."]


def test_trailing_bar_is_accepted() -> None:
    assert validate_alphatex(_guitar("3.2.4 3.2.4 3.2.4 3.2.4 |")).valid
