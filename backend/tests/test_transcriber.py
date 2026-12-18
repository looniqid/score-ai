"""Tests for app.services.transcriber (Step 3.1).

The fast section covers ``sanitize_title``; the marked ``slow`` tests run
the real basic-pitch ONNX model on small synthetic WAVs (a stepped
harmonic melody and pure silence) and feed the results through the
converter + deterministic validator.
"""

import re
from pathlib import Path

import pretty_midi
import pytest
from conftest import write_melody_wav, write_wav

from app.services.alphatex_validator import validate_alphatex
from app.services.transcriber import (
    _debug_midi_filename,
    _save_debug_midi,
    convert_midi_to_validated_alphatex,
    sanitize_title,
    transcribe_wav,
)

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


# --- Step 3.4c: raw MIDI debug export (SAVE_DEBUG_MIDI_DIR, fast) --------------


def _single_note_midi() -> pretty_midi.PrettyMIDI:
    pm = pretty_midi.PrettyMIDI(initial_tempo=90, resolution=480)
    inst = pretty_midi.Instrument(program=25)
    inst.notes.append(pretty_midi.Note(velocity=100, pitch=60, start=0.0, end=0.5))
    pm.instruments.append(inst)
    return pm


def test_debug_midi_export_disabled_writes_no_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("SAVE_DEBUG_MIDI_DIR", raising=False)
    path, error = _save_debug_midi(_single_note_midi(), "song")
    assert path is None and error is None
    assert not any(tmp_path.iterdir())


def test_debug_midi_export_whitespace_only_env_is_disabled(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("SAVE_DEBUG_MIDI_DIR", "   ")
    path, error = _save_debug_midi(_single_note_midi(), "song")
    assert path is None and error is None


def test_debug_midi_export_enabled_saves_raw_midi(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    debug_dir = tmp_path / "debug" / "nested"  # must be created on demand
    monkeypatch.setenv("SAVE_DEBUG_MIDI_DIR", str(debug_dir))
    path, error = _save_debug_midi(_single_note_midi(), "Windsong")
    assert error is None
    assert path == debug_dir / "Windsong_raw.mid"
    assert path is not None and path.exists()
    reloaded = pretty_midi.PrettyMIDI(str(path))
    assert reloaded.instruments[0].notes[0].pitch == 60


def test_debug_midi_filename_sanitizes_unsafe_and_falls_back() -> None:
    assert _debug_midi_filename('a<b:c"d?e') == "a_b_c_d_e_raw.mid"
    assert _debug_midi_filename("???") == "debug_raw.mid"
    assert _debug_midi_filename("") == "debug_raw.mid"


def test_transcribe_wav_saves_debug_midi_before_filtering(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, sine_wav: Path
) -> None:
    # basic-pitch is stubbed out (fast test): the raw model output must be
    # written before any converter cleanup, and the export reported in
    # ConversionResult.warnings.
    import basic_pitch.inference as basic_pitch_inference

    raw = _single_note_midi()
    monkeypatch.setattr("app.services.transcriber._get_model", lambda: object())
    monkeypatch.setattr(
        basic_pitch_inference, "predict", lambda **kwargs: (None, raw, None)
    )
    monkeypatch.setenv("SAVE_DEBUG_MIDI_DIR", str(tmp_path / "dbg"))
    result = transcribe_wav(sine_wav, instrument="piano", title="Debug Song")
    saved = tmp_path / "dbg" / "Debug Song_raw.mid"
    assert saved.exists()
    assert pretty_midi.PrettyMIDI(str(saved)).instruments[0].notes[0].pitch == 60
    assert any("raw unfiltered basic-pitch MIDI" in w for w in result.warnings)


# --- Step 3.4c: env-driven ceiling & delayed-sustain wiring (fast) --------------


def _fret_ceiling_midi() -> pretty_midi.PrettyMIDI:
    pm = pretty_midi.PrettyMIDI(initial_tempo=90, resolution=480)
    inst = pretty_midi.Instrument(program=25)
    inst.notes.append(pretty_midi.Note(velocity=100, pitch=76, start=0.0, end=0.5))
    inst.notes.append(pretty_midi.Note(velocity=100, pitch=79, start=0.5, end=1.0))
    pm.instruments.append(inst)
    return pm


def test_max_guitar_fret_audio_env_drops_high_fret_notes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Audio-path style call (env-driven drop-high + ceiling): MIDI 79 (fret
    # 15) is dropped while MIDI 76 (fret 12) survives.
    monkeypatch.setenv("MAX_GUITAR_FRET_AUDIO", "12")
    monkeypatch.delenv("DROP_HIGH_OUT_OF_RANGE_NOTES", raising=False)
    result = convert_midi_to_validated_alphatex(
        _fret_ceiling_midi(), instrument="guitar", use_tuttut=False
    )
    assert any("high-fret" in w for w in result.warnings)
    assert "12.1" in result.alphatex  # MIDI 76 kept
    assert "15.1" not in result.alphatex  # MIDI 79 dropped


def test_direct_midi_upload_path_bypasses_audio_fret_ceiling(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # The direct .mid upload path passes drop_high_out_of_range=False, so
    # the env ceiling never resolves and MIDI 79 keeps the folding rules.
    monkeypatch.setenv("MAX_GUITAR_FRET_AUDIO", "12")
    result = convert_midi_to_validated_alphatex(
        _fret_ceiling_midi(),
        instrument="guitar",
        use_tuttut=False,
        drop_high_out_of_range=False,
        overtone_filter_enabled=False,
    )
    assert not any("high-fret" in w for w in result.warnings)
    assert "15.1" in result.alphatex


def test_delayed_sustain_overtone_env_ratio_wires_through(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # The env default OVERTONE_SUSTAIN_VELOCITY_RATIO=1.0 reaches the
    # converter through the audio-path style call.
    monkeypatch.delenv("OVERTONE_SUSTAIN_VELOCITY_RATIO", raising=False)
    monkeypatch.delenv("OVERTONE_FILTER_ENABLED", raising=False)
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
    result = convert_midi_to_validated_alphatex(
        pm, instrument="guitar", use_tuttut=False
    )
    assert any("delayed sustain" in w for w in result.warnings)
