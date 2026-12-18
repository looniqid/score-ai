"""Tests for app.services.transcriber (Step 3.1).

The fast section covers ``sanitize_title``; the marked ``slow`` tests run
the real basic-pitch ONNX model on small synthetic WAVs (a stepped
harmonic melody and pure silence) and feed the results through the
converter + deterministic validator.
"""

import re
from pathlib import Path

import pytest
from conftest import write_melody_wav, write_wav

from app.services.alphatex_validator import validate_alphatex
from app.services.transcriber import sanitize_title, transcribe_wav

_MELODY = [(0.5, 261.63), (0.5, 329.63), (0.5, 392.0), (0.5, 523.25)]


# --- sanitize_title (pure, fast) -------------------------------------------


def test_sanitize_title_strips_quotes_backslashes_and_control_chars() -> None:
    raw = 'My "Cool"\\Song\n\r\tTitle\x00\x1b'
    assert sanitize_title(raw) == "My 'Cool' Song Title"


def test_sanitize_title_collapses_whitespace() -> None:
    assert sanitize_title("   a \n b   ") == "a b"


def test_sanitize_title_falls_back_to_untitled() -> None:
    assert sanitize_title("") == "Untitled"
    assert sanitize_title("\\\x00\n\r\t") == "Untitled"
    assert sanitize_title("\x00\x01") == "Untitled"


def test_sanitize_title_converts_quotes_to_apostrophes() -> None:
    assert sanitize_title('""') == "''"


def test_sanitize_title_truncates_long_titles() -> None:
    assert len(sanitize_title("x" * 500)) == 100


# --- Real ONNX integration -------------------------------------------------


@pytest.mark.slow
def test_transcribe_real_melody_round_trips_through_validator(tmp_path: Path) -> None:
    wav = write_melody_wav(tmp_path / "melody.wav", _MELODY)
    result = transcribe_wav(wav, instrument="piano")
    validation = validate_alphatex(result.alphatex)
    assert validation.valid, f"transcriber output invalid: {validation.errors}"
    assert "\\ts 4 4" in result.alphatex
    assert "\\tempo" in result.alphatex
    assert 20 <= result.bpm <= 400
    # basic-pitch must detect at least one note (non-empty conversion path).
    assert re.search(r"[a-g]#?\d+\.\d+", result.alphatex), (
        "expected at least one pitched note in the alphaTex"
    )


@pytest.mark.slow
def test_transcribe_guitar_mode_produces_valid_tab_with_notes(tmp_path: Path) -> None:
    wav = write_melody_wav(tmp_path / "melody.wav", _MELODY)
    result = transcribe_wav(wav, instrument="guitar", title='Bad "Title"\nLine')
    validation = validate_alphatex(result.alphatex)
    assert validation.valid, f"transcriber output invalid: {validation.errors}"
    assert "\\instrument 25" in result.alphatex
    # At least one fret.string.duration note token.
    assert re.search(r"\d+\.\d+\.\d+", result.alphatex), (
        "expected at least one fretted note in the alphaTex"
    )
    # The title was sanitized before reaching the header.
    assert '\\title "Bad \'Title\' Line"' in result.alphatex


@pytest.mark.slow
def test_transcribe_silence_produces_rest_only_score_gracefully(tmp_path: Path) -> None:
    wav = write_wav(tmp_path / "silence.wav", duration_s=1.0, frequencies=())
    result = transcribe_wav(wav, instrument="piano")
    validation = validate_alphatex(result.alphatex)
    assert validation.valid, f"silence output invalid: {validation.errors}"
    assert any("No notes detected" in w for w in result.warnings)


@pytest.mark.slow
def test_transcribe_invalid_instrument_raises_value_error(tmp_path: Path) -> None:
    wav = write_wav(tmp_path / "sine.wav", duration_s=0.5, frequencies=(440.0,))
    with pytest.raises(ValueError, match="banjo"):
        transcribe_wav(wav, instrument="banjo")
