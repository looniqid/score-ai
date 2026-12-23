"""Tests for app.services.transcriber (Step 3.1).

The fast section covers ``sanitize_title``; the marked ``slow`` tests run
the real basic-pitch ONNX model on small synthetic WAVs (a stepped
harmonic melody and pure silence) and feed the results through the
converter + deterministic validator.
"""

import math
import re
import statistics
import struct
import wave
from pathlib import Path

import pretty_midi
import pytest
from conftest import write_melody_wav, write_wav

from app.services.alphatex_validator import validate_alphatex
from app.services.transcriber import (
    _debug_midi_filename,
    _extract_beat_times,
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


# --- Step 3.6: audio beat tracking (fast) -------------------------------------


def test_use_audio_beat_tracking_env_parsing(monkeypatch: pytest.MonkeyPatch) -> None:
    from app.config import get_use_audio_beat_tracking

    monkeypatch.delenv("USE_AUDIO_BEAT_TRACKING", raising=False)
    assert get_use_audio_beat_tracking() is True  # default on
    for off in ("false", "0", "no", "off", "FALSE", "OFF"):
        monkeypatch.setenv("USE_AUDIO_BEAT_TRACKING", off)
        assert get_use_audio_beat_tracking() is False
    monkeypatch.setenv("USE_AUDIO_BEAT_TRACKING", "true")
    assert get_use_audio_beat_tracking() is True


def test_extract_beat_times_returns_none_for_short_audio(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("USE_AUDIO_BEAT_TRACKING", raising=False)
    wav = write_wav(tmp_path / "short.wav", duration_s=1.0, frequencies=(440.0,))
    assert _extract_beat_times(wav) is None


def test_extract_beat_times_silence_yields_no_beats(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("USE_AUDIO_BEAT_TRACKING", raising=False)
    wav = write_wav(tmp_path / "silence.wav", duration_s=4.0, frequencies=())
    assert _extract_beat_times(wav) is None


def _write_click_track_wav(
    path: Path,
    *,
    duration_s: float = 6.0,
    period_s: float = 0.5,
    sample_rate: int = 22050,
) -> Path:
    """A metronome-like click track (short 880 Hz bursts) for beat tracking."""
    n_frames = int(duration_s * sample_rate)
    frames = bytearray(n_frames * 2)
    burst = int(0.06 * sample_rate)
    for k in range(int(duration_s / period_s) + 1):
        start = int(round(k * period_s * sample_rate))
        for i in range(burst):
            idx = start + i
            if idx >= n_frames:
                break
            value = int(0.8 * math.sin(2.0 * math.pi * 880.0 * i / sample_rate) * 32767)
            frames[2 * idx : 2 * idx + 2] = struct.pack("<h", value)
    with wave.open(str(path), "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(sample_rate)
        wav.writeframes(bytes(frames))
    return path


def test_extract_beat_times_locks_onto_click_track(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Real librosa run: a 120 BPM click track (bursts every 0.5 s) must
    # yield a sanitized, strictly increasing beat grid at that pulse.
    monkeypatch.delenv("USE_AUDIO_BEAT_TRACKING", raising=False)
    wav = _write_click_track_wav(tmp_path / "clicks.wav", duration_s=6.0, period_s=0.5)
    beats = _extract_beat_times(wav)
    assert beats is not None
    assert len(beats) >= 4
    assert all(0.0 <= b <= 6.0 for b in beats)
    periods = [b - a for a, b in zip(beats, beats[1:])]
    assert statistics.median(periods) == pytest.approx(0.5, abs=0.1)


def test_extract_beat_times_uses_librosa_onset_strength_pipeline(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Wiring check with librosa monkeypatched: 22050 Hz sample rate, hop
    # length 512 for both onset_strength and beat_track, and the returned
    # beat frames converted to seconds and sanitized.
    import librosa
    import numpy as np

    monkeypatch.delenv("USE_AUDIO_BEAT_TRACKING", raising=False)
    seen: dict = {}

    def fake_load(path, sr=None, mono=None):
        seen["load_sr"] = sr
        return np.zeros(22050 * 4, dtype=np.float32), sr

    def fake_onset_strength(*, y=None, sr=None, hop_length=None):
        seen["onset_hop"] = hop_length
        return np.zeros(64, dtype=np.float32)

    def fake_beat_track(*, onset_envelope=None, sr=None, hop_length=None):
        seen["beat_hop"] = hop_length
        return 60.0, [0, 43, 86, 129, 172]

    monkeypatch.setattr(librosa, "load", fake_load)
    monkeypatch.setattr(librosa.onset, "onset_strength", fake_onset_strength)
    monkeypatch.setattr(librosa.beat, "beat_track", fake_beat_track)
    beats = _extract_beat_times(tmp_path / "missing.wav")  # load is faked
    assert seen == {"load_sr": 22050, "onset_hop": 512, "beat_hop": 512}
    assert beats is not None
    assert len(beats) == 5
    assert beats[1] == pytest.approx(43 * 512 / 22050)


def test_extract_beat_times_env_disable_never_touches_librosa(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import librosa

    monkeypatch.setenv("USE_AUDIO_BEAT_TRACKING", "false")
    called = {"load": False}

    def fake_load(*args, **kwargs):
        called["load"] = True
        raise RuntimeError("librosa.load must not run when beat tracking is off")

    monkeypatch.setattr(librosa, "load", fake_load)
    assert _extract_beat_times(tmp_path / "x.wav") is None
    assert not called["load"]


def _four_note_midi() -> pretty_midi.PrettyMIDI:
    """A 4-note melody (one note per second) for the wiring spy tests."""
    pm = pretty_midi.PrettyMIDI(initial_tempo=60, resolution=480)
    inst = pretty_midi.Instrument(program=1)
    for i, pitch in enumerate((60, 62, 64, 65)):
        inst.notes.append(
            pretty_midi.Note(velocity=100, pitch=pitch, start=float(i), end=i + 0.9)
        )
    pm.instruments.append(inst)
    return pm


def _stub_basic_pitch(monkeypatch: pytest.MonkeyPatch) -> None:
    """Stub the ONNX model + predict so transcribe_wav runs without audio ML."""
    import basic_pitch.inference as basic_pitch_inference

    monkeypatch.setattr("app.services.transcriber._get_model", lambda: object())
    monkeypatch.setattr(
        basic_pitch_inference, "predict", lambda **kwargs: (None, _four_note_midi(), None)
    )


def test_transcribe_wav_forwards_extracted_beat_times(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, sine_wav: Path
) -> None:
    # Wiring spy: the beats extracted from the WAV must reach
    # convert_midi_to_validated_alphatex as beat_times (and the extracted
    # grid produces a valid, beat-synchronous score).
    import app.services.transcriber as transcriber_mod

    _stub_basic_pitch(monkeypatch)
    fake_beats = [0.0, 1.0, 2.0, 3.0, 4.0]
    monkeypatch.setattr(
        transcriber_mod, "_extract_beat_times", lambda wav, **kwargs: list(fake_beats)
    )
    captured: dict = {}
    real_convert = transcriber_mod.convert_midi_to_validated_alphatex

    def spy(*args, **kwargs):
        captured.update(kwargs)
        return real_convert(*args, **kwargs)

    monkeypatch.setattr(transcriber_mod, "convert_midi_to_validated_alphatex", spy)
    result = transcribe_wav(sine_wav, instrument="piano", title="Beats")
    assert captured.get("beat_times") == fake_beats
    # Extraction succeeded, so no fixed-grid fallback warning is appended.
    assert not any("no usable beat grid" in w for w in result.warnings)
    assert any("beat-synchronous" in w for w in result.warnings)
    assert validate_alphatex(result.alphatex).valid


def test_transcribe_wav_warns_when_beat_tracking_finds_no_grid(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, sine_wav: Path
) -> None:
    import app.services.transcriber as transcriber_mod

    _stub_basic_pitch(monkeypatch)
    monkeypatch.setattr(
        transcriber_mod, "_extract_beat_times", lambda wav, **kwargs: None
    )
    monkeypatch.delenv("USE_AUDIO_BEAT_TRACKING", raising=False)
    captured: dict = {}
    real_convert = transcriber_mod.convert_midi_to_validated_alphatex

    def spy(*args, **kwargs):
        captured.update(kwargs)
        return real_convert(*args, **kwargs)

    monkeypatch.setattr(transcriber_mod, "convert_midi_to_validated_alphatex", spy)
    result = transcribe_wav(sine_wav, instrument="piano")
    # beat_times=None was forwarded and the fallback warning was appended.
    assert captured.get("beat_times") is None
    assert any("no usable beat grid" in w for w in result.warnings)


def test_transcribe_wav_env_disable_skips_beat_tracking_and_warning(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, sine_wav: Path
) -> None:
    # With USE_AUDIO_BEAT_TRACKING=false the extraction returns None without
    # touching librosa, and no fallback warning is reported (the user turned
    # the feature off on purpose).
    _stub_basic_pitch(monkeypatch)
    monkeypatch.setenv("USE_AUDIO_BEAT_TRACKING", "false")
    result = transcribe_wav(sine_wav, instrument="piano")
    assert not any("no usable beat grid" in w for w in result.warnings)


# --- v2 Step 1: per-request advanced option overrides (fast) ------------------


def test_extract_beat_times_enabled_override_false_skips_librosa(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import librosa

    # Env toggle ON but request override enabled=False: librosa must never
    # be touched and None is returned.
    monkeypatch.setenv("USE_AUDIO_BEAT_TRACKING", "true")
    called = {"load": False}

    def fake_load(*args, **kwargs):
        called["load"] = True
        raise RuntimeError("librosa.load must not run when the override is off")

    monkeypatch.setattr(librosa, "load", fake_load)
    assert _extract_beat_times(tmp_path / "x.wav", enabled=False) is None
    assert not called["load"]


def test_extract_beat_times_enabled_override_true_runs_despite_env_off(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import librosa
    import numpy as np

    # Env toggle OFF but request override enabled=True: the librosa pipeline
    # runs anyway (same wiring as the env-driven test above).
    monkeypatch.setenv("USE_AUDIO_BEAT_TRACKING", "false")
    seen: dict = {}

    def fake_load(path, sr=None, mono=None):
        seen["load_sr"] = sr
        return np.zeros(22050 * 4, dtype=np.float32), sr

    def fake_onset_strength(*, y=None, sr=None, hop_length=None):
        seen["onset_hop"] = hop_length
        return np.zeros(64, dtype=np.float32)

    def fake_beat_track(*, onset_envelope=None, sr=None, hop_length=None):
        seen["beat_hop"] = hop_length
        return 60.0, [0, 43, 86, 129, 172]

    monkeypatch.setattr(librosa, "load", fake_load)
    monkeypatch.setattr(librosa.onset, "onset_strength", fake_onset_strength)
    monkeypatch.setattr(librosa.beat, "beat_track", fake_beat_track)
    beats = _extract_beat_times(tmp_path / "missing.wav", enabled=True)
    assert seen == {"load_sr": 22050, "onset_hop": 512, "beat_hop": 512}
    assert beats is not None
    assert len(beats) == 5


def test_transcribe_wav_forwards_advanced_overrides(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, sine_wav: Path
) -> None:
    # Wiring spy: the four request-level overrides must reach
    # convert_midi_to_validated_alphatex, and the resolved beat-tracking
    # value must reach _extract_beat_times (override False -> enabled=False,
    # no fixed-grid fallback warning).
    import app.services.transcriber as transcriber_mod

    _stub_basic_pitch(monkeypatch)
    seen: dict = {}

    def fake_extract(wav, enabled=None):
        seen["enabled"] = enabled
        return None

    monkeypatch.setattr(transcriber_mod, "_extract_beat_times", fake_extract)
    captured: dict = {}
    real_convert = transcriber_mod.convert_midi_to_validated_alphatex

    def spy(*args, **kwargs):
        captured.update(kwargs)
        return real_convert(*args, **kwargs)

    monkeypatch.setattr(transcriber_mod, "convert_midi_to_validated_alphatex", spy)
    result = transcribe_wav(
        sine_wav,
        instrument="guitar",
        use_audio_beat_tracking=False,
        overtone_filter_enabled=False,
        drop_high_out_of_range_notes=True,
        max_guitar_fret_audio=12,
    )
    assert seen["enabled"] is False
    assert captured.get("overtone_filter_enabled") is False
    assert captured.get("drop_high_out_of_range") is True
    assert captured.get("max_fret_audio") == 12
    assert captured.get("beat_times") is None
    # Beat tracking was turned off on purpose: no fallback warning.
    assert not any("no usable beat grid" in w for w in result.warnings)
    assert validate_alphatex(result.alphatex).valid


def test_transcribe_wav_resolved_beat_flag_follows_env_default(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, sine_wav: Path
) -> None:
    # No override supplied: _extract_beat_times receives the env default.
    import app.services.transcriber as transcriber_mod

    _stub_basic_pitch(monkeypatch)
    monkeypatch.delenv("USE_AUDIO_BEAT_TRACKING", raising=False)
    seen: dict = {}

    def fake_extract(wav, enabled=None):
        seen["enabled"] = enabled
        return None

    monkeypatch.setattr(transcriber_mod, "_extract_beat_times", fake_extract)
    transcribe_wav(sine_wav, instrument="piano")
    assert seen["enabled"] is True


def test_transcribe_wav_beat_override_off_silences_fallback_warning(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, sine_wav: Path
) -> None:
    # Env default is ON (so extraction "fails"), but the request override
    # turned beat tracking OFF: no fallback warning may be appended.
    import app.services.transcriber as transcriber_mod

    _stub_basic_pitch(monkeypatch)
    monkeypatch.delenv("USE_AUDIO_BEAT_TRACKING", raising=False)
    monkeypatch.setattr(
        transcriber_mod, "_extract_beat_times", lambda wav, **kwargs: None
    )
    result = transcribe_wav(sine_wav, instrument="piano", use_audio_beat_tracking=False)
    assert not any("no usable beat grid" in w for w in result.warnings)


# --- v2 Step 2: transcription backend + sensitivity preset wiring (fast) -------


def _stub_predict_capturing(
    monkeypatch: pytest.MonkeyPatch, captured: dict
) -> None:
    """Stub the ONNX model + a kwargs-capturing predict (no audio ML)."""
    import basic_pitch.inference as basic_pitch_inference

    monkeypatch.setattr("app.services.transcriber._get_model", lambda: object())

    def fake_predict(**kwargs):
        captured.update(kwargs)
        return (None, _four_note_midi(), None)

    monkeypatch.setattr(basic_pitch_inference, "predict", fake_predict)


def test_transcribe_wav_forwards_clean_preset_to_predict(
    monkeypatch: pytest.MonkeyPatch, sine_wav: Path
) -> None:
    captured: dict = {}
    _stub_predict_capturing(monkeypatch, captured)
    monkeypatch.delenv("BASIC_PITCH_ONSET_THRESHOLD", raising=False)
    monkeypatch.delenv("BASIC_PITCH_FRAME_THRESHOLD", raising=False)
    monkeypatch.delenv("BASIC_PITCH_MIN_NOTE_LENGTH_MS", raising=False)
    result = transcribe_wav(sine_wav, instrument="piano", transcription_preset="clean")
    assert captured["onset_threshold"] == 0.65
    assert captured["frame_threshold"] == 0.45
    assert captured["minimum_note_length"] == 160.0
    # Non-default preset is surfaced for easy A/B comparison.
    assert any("preset 'clean'" in w for w in result.warnings)


def test_transcribe_wav_forwards_sensitive_preset_to_predict(
    monkeypatch: pytest.MonkeyPatch, sine_wav: Path
) -> None:
    captured: dict = {}
    _stub_predict_capturing(monkeypatch, captured)
    result = transcribe_wav(
        sine_wav, instrument="piano", transcription_preset="sensitive"
    )
    assert captured["onset_threshold"] == 0.35
    assert captured["frame_threshold"] == 0.2
    assert captured["minimum_note_length"] == 90.0
    assert any("preset 'sensitive'" in w for w in result.warnings)


def test_transcribe_wav_default_uses_env_values_with_no_warning(
    monkeypatch: pytest.MonkeyPatch, sine_wav: Path
) -> None:
    # Default backward compatibility: no backend/preset given -> the env
    # BASIC_PITCH_* values reach predict() exactly as before, and no
    # engine/preset warning is appended.
    captured: dict = {}
    _stub_predict_capturing(monkeypatch, captured)
    monkeypatch.setenv("BASIC_PITCH_ONSET_THRESHOLD", "0.42")
    monkeypatch.setenv("BASIC_PITCH_FRAME_THRESHOLD", "0.31")
    monkeypatch.setenv("BASIC_PITCH_MIN_NOTE_LENGTH_MS", "111.0")
    monkeypatch.delenv("TRANSCRIPTION_BACKEND", raising=False)
    monkeypatch.delenv("TRANSCRIPTION_PRESET", raising=False)
    result = transcribe_wav(sine_wav, instrument="piano")
    assert captured["onset_threshold"] == 0.42
    assert captured["frame_threshold"] == 0.31
    assert captured["minimum_note_length"] == 111.0
    assert not any("Transcribed with backend" in w for w in result.warnings)


def test_transcribe_wav_explicit_balanced_and_default_backend_are_noops(
    monkeypatch: pytest.MonkeyPatch, sine_wav: Path
) -> None:
    # Explicit "balanced" + "basic_pitch" (the defaults) behave exactly like
    # omitting both: env values win, no non-default warning.
    captured: dict = {}
    _stub_predict_capturing(monkeypatch, captured)
    monkeypatch.setenv("BASIC_PITCH_ONSET_THRESHOLD", "0.42")
    monkeypatch.delenv("TRANSCRIPTION_BACKEND", raising=False)
    monkeypatch.delenv("TRANSCRIPTION_PRESET", raising=False)
    result = transcribe_wav(
        sine_wav,
        instrument="piano",
        transcription_backend="basic_pitch",
        transcription_preset="balanced",
    )
    assert captured["onset_threshold"] == 0.42
    assert not any("Transcribed with backend" in w for w in result.warnings)


def test_transcribe_wav_env_default_preset_counts_as_default(
    monkeypatch: pytest.MonkeyPatch, sine_wav: Path
) -> None:
    # A server env default of TRANSCRIPTION_PRESET=clean resolves clean as
    # "the default" -> no non-default warning, clean params forwarded.
    captured: dict = {}
    _stub_predict_capturing(monkeypatch, captured)
    monkeypatch.setenv("TRANSCRIPTION_PRESET", "clean")
    result = transcribe_wav(sine_wav, instrument="piano")
    assert captured["onset_threshold"] == 0.65
    assert not any("Transcribed with backend" in w for w in result.warnings)


def test_transcribe_wav_unknown_preset_raises_value_error(
    monkeypatch: pytest.MonkeyPatch, sine_wav: Path
) -> None:
    _stub_basic_pitch(monkeypatch)
    with pytest.raises(ValueError, match="turbo"):
        transcribe_wav(sine_wav, instrument="piano", transcription_preset="turbo")


def test_transcribe_wav_unknown_backend_raises_value_error(
    monkeypatch: pytest.MonkeyPatch, sine_wav: Path
) -> None:
    _stub_basic_pitch(monkeypatch)
    with pytest.raises(ValueError, match="neural_db"):
        transcribe_wav(sine_wav, instrument="piano", transcription_backend="neural_db")


def test_transcribe_wav_rejects_invalid_arrangement_mode(
    monkeypatch: pytest.MonkeyPatch, sine_wav: Path
) -> None:
    # A typo'd ARRANGEMENT_MODE env value (or request override) fails
    # loudly with ValueError (mapped to 422 by the API layer), matching
    # the TRANSCRIPTION_BACKEND/PRESET convention -- never silently
    # coerced to a mode.
    _stub_basic_pitch(monkeypatch)
    monkeypatch.setenv("ARRANGEMENT_MODE", "jazzy")
    with pytest.raises(ValueError, match="arrangement_mode"):
        transcribe_wav(sine_wav, instrument="piano")
    # An explicit invalid request override fails the same way.
    with pytest.raises(ValueError, match="arrangement_mode"):
        transcribe_wav(sine_wav, instrument="piano", arrangement_mode="jazzy")
    # And the valid values resolve cleanly through the env default.
    monkeypatch.setenv("ARRANGEMENT_MODE", "faithful")
    result = transcribe_wav(sine_wav, instrument="piano")
    assert validate_alphatex(result.alphatex).valid

