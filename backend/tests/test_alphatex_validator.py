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


# --- Step 3.3: duplicate strings, chord size, dotted ties/rests --------------


def test_duplicate_string_in_chord_is_error() -> None:
    result = validate_alphatex(_guitar("3.2.4 (3.2 0.2).4 3.3.4 3.4.4"))
    assert not result.valid
    assert any("duplicate string" in e for e in result.errors)


def test_duplicate_tie_strings_in_chord_is_error() -> None:
    result = validate_alphatex(_guitar("0.6.4 (-.6 -.6).4 3.3.4 3.4.4"))
    assert not result.valid
    assert any("duplicate string" in e for e in result.errors)


def test_seven_note_fretted_chord_is_error() -> None:
    result = validate_alphatex(
        _guitar("(1.1 1.2 1.3 1.4 1.5 1.6 2.1).4 3.3.4 3.4.4 r.4")
    )
    assert not result.valid
    assert any("at most 6" in e for e in result.errors)


def test_large_piano_chord_is_still_valid() -> None:
    # Pitched chords are not string-limited; only fretted chords are.
    assert validate_alphatex(_piano("(c4 d4 e4 f4 g4 a4 b4).4 c4.4 c4.4 c4.4")).valid


def test_mixed_struck_and_tied_chord_is_valid() -> None:
    assert validate_alphatex(
        _guitar("0.6.4 (-.6 3.2).4 (-.6 1.3).4 (0.1 2.2).4")
    ).valid


def test_dotted_tie_is_valid_and_counted() -> None:
    # 1 (quarter) + 1.5 (dotted quarter) + 0.5 (eighth) + 1 (quarter) = 4.
    assert validate_alphatex(_guitar("3.2.4 -.2.4{d} r.8 3.3.4")).valid
    result = validate_alphatex(_guitar("3.2.4 -.2.4{d} r.8 3.3.8"))
    assert not result.valid  # 3.5 quarters != 4


def test_dotted_chord_is_valid_and_counted() -> None:
    assert validate_alphatex(_guitar("(3.5 2.4).4{d} r.8 3.2.4 3.3.4")).valid


def test_dotted_rest_is_valid_and_counted() -> None:
    assert validate_alphatex(_guitar("r.4{d} r.8 3.2.4 3.3.4")).valid
    result = validate_alphatex(_guitar("r.4{d} r.8 3.2.4"))
    assert not result.valid  # 3.5 quarters != 4

