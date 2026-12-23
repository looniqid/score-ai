"""Tests for POST /api/transcribe (Step 3.1) plus Step 1 endpoint regressions.

Fast tests mock yt-dlp / the transcriber; the marked ``slow`` tests run
the real ffmpeg + basic-pitch ONNX pipeline on a small synthetic WAV.
Step 3.4/3.5 tests cover lead-melody mode and direct ``.mid`` uploads
(which must skip ffmpeg and basic-pitch entirely).
"""

import re
import shutil
from pathlib import Path

import pretty_midi
import pytest
from conftest import write_melody_wav, write_wav
from fastapi.testclient import TestClient

from app.main import app
from app.services.alphatex_validator import validate_alphatex
from app.services.audio_fetcher import AudioFetchError
from app.services.midi_to_alphatex import ConversionResult
from app.services.transcriber import TranscriptionError

client = TestClient(app)

_MELODY = [(0.5, 261.63), (0.5, 329.63), (0.5, 392.0), (0.5, 523.25)]


# --- Step 1 regression: /api/health and /api/mock-score stay intact ------


def test_health_still_returns_ok() -> None:
    response = client.get("/api/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_mock_score_still_returns_two_measure_alphatex() -> None:
    response = client.get("/api/mock-score")
    assert response.status_code == 200
    data = response.json()
    assert data["bpm"] == 90
    assert data["time_signature"] == "4/4"
    assert data["instrument"] == "guitar"
    assert "\\instrument 25" in data["alphatex"]


# --- Request validation ---------------------------------------------------


def test_rejects_file_and_url_together() -> None:
    response = client.post(
        "/api/transcribe",
        files={"file": ("a.wav", b"xx", "audio/wav")},
        data={"url": "https://example.com/video"},
    )
    assert response.status_code == 422
    assert response.json()["detail"]["code"] == "mutually_exclusive_source"


def test_rejects_neither_file_nor_url() -> None:
    response = client.post("/api/transcribe", data={})
    assert response.status_code == 422
    assert response.json()["detail"]["code"] == "mutually_exclusive_source"


def test_rejects_invalid_instrument() -> None:
    response = client.post(
        "/api/transcribe",
        files={"file": ("a.wav", b"xx", "audio/wav")},
        data={"instrument": "banjo"},
    )
    assert response.status_code == 422
    assert response.json()["detail"]["code"] == "invalid_instrument"


def test_rejects_invalid_quantize() -> None:
    response = client.post(
        "/api/transcribe",
        files={"file": ("a.wav", b"xx", "audio/wav")},
        data={"quantize": "32nd"},
    )
    assert response.status_code == 422
    assert response.json()["detail"]["code"] == "invalid_quantize"


def test_rejects_invalid_mode() -> None:
    response = client.post(
        "/api/transcribe",
        files={"file": ("a.wav", b"xx", "audio/wav")},
        data={"mode": "banjo"},
    )
    assert response.status_code == 422
    assert response.json()["detail"]["code"] == "invalid_mode"


def test_rejects_unsupported_extension() -> None:
    response = client.post(
        "/api/transcribe",
        files={"file": ("song.txt", b"xx", "text/plain")},
    )
    assert response.status_code == 422
    assert response.json()["detail"]["code"] == "unsupported_audio_format"


def test_rejects_oversized_upload(monkeypatch) -> None:
    monkeypatch.setenv("MAX_UPLOAD_MB", "1")
    payload = b"x" * (1024 * 1024 + 100)
    response = client.post(
        "/api/transcribe",
        files={"file": ("big.wav", payload, "audio/wav")},
    )
    assert response.status_code == 413
    assert response.json()["detail"]["code"] == "upload_too_large"


# --- Error paths through the pipeline -------------------------------------


def test_url_download_failure_returns_400(monkeypatch) -> None:
    def _fail(url, workspace, **kwargs):
        raise AudioFetchError("Could not download audio from the provided URL: boom")

    monkeypatch.setattr("app.main.download_audio", _fail)
    response = client.post(
        "/api/transcribe", data={"url": "https://example.com/video"}
    )
    assert response.status_code == 400
    assert response.json()["detail"]["code"] == "audio_fetch_failed"


def test_ffmpeg_unavailable_returns_503(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(shutil, "which", lambda name: None)
    wav = write_wav(tmp_path / "s.wav", duration_s=0.3, frequencies=(440.0,))
    response = client.post(
        "/api/transcribe",
        files={"file": ("s.wav", wav.read_bytes(), "audio/wav")},
    )
    assert response.status_code == 503
    assert response.json()["detail"]["code"] == "ffmpeg_unavailable"


def test_invalid_time_signature_maps_to_422(tmp_path: Path, monkeypatch) -> None:
    def _raise_value_error(*args, **kwargs):
        raise ValueError("invalid time_signature 'not-a-ts'")

    # Stub ffmpeg + duration probing like _stub_audio_pipeline so the fast
    # suite never depends on a system ffmpeg binary (503 on bare runners).
    monkeypatch.setattr(
        "app.main.normalize_to_wav",
        lambda input_path, workspace, **kwargs: Path(workspace) / "fake.wav",
    )
    monkeypatch.setattr(
        "app.main.enforce_duration_limit",
        lambda wav_path, max_duration_s: 1.0,
    )
    monkeypatch.setattr("app.main.transcribe_wav", _raise_value_error)
    wav = write_wav(tmp_path / "s.wav", duration_s=0.3, frequencies=(440.0,))
    response = client.post(
        "/api/transcribe",
        files={"file": ("s.wav", wav.read_bytes(), "audio/wav")},
        data={"time_signature": "not-a-ts"},
    )
    assert response.status_code == 422
    assert response.json()["detail"]["code"] == "invalid_parameter"


def test_transcription_internal_failure_returns_500(
    tmp_path: Path, monkeypatch
) -> None:
    def _raise_transcription_error(*args, **kwargs):
        raise TranscriptionError("boom")

    # Stub ffmpeg + duration probing like _stub_audio_pipeline so the fast
    # suite never depends on a system ffmpeg binary (503 on bare runners).
    monkeypatch.setattr(
        "app.main.normalize_to_wav",
        lambda input_path, workspace, **kwargs: Path(workspace) / "fake.wav",
    )
    monkeypatch.setattr(
        "app.main.enforce_duration_limit",
        lambda wav_path, max_duration_s: 1.0,
    )
    monkeypatch.setattr("app.main.transcribe_wav", _raise_transcription_error)
    wav = write_wav(tmp_path / "s.wav", duration_s=0.3, frequencies=(440.0,))
    response = client.post(
        "/api/transcribe",
        files={"file": ("s.wav", wav.read_bytes(), "audio/wav")},
    )
    assert response.status_code == 500
    assert response.json()["detail"]["code"] == "transcription_failed"


# --- Temp workspace cleanup guarantees ------------------------------------


def test_temp_workspaces_are_cleaned_after_failed_request(
    tmp_path: Path, monkeypatch
) -> None:
    monkeypatch.setenv("TEMP_DIR", str(tmp_path))
    response = client.post(
        "/api/transcribe",
        files={"file": ("song.txt", b"xx", "text/plain")},
    )
    assert response.status_code == 422
    assert list(tmp_path.glob("score_ai_*")) == []


# --- Real end-to-end integration (ffmpeg + basic-pitch ONNX) --------------


@pytest.mark.slow
def test_transcribe_upload_end_to_end(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("TEMP_DIR", str(tmp_path))
    wav = write_melody_wav(tmp_path / "melody.wav", _MELODY)
    # The file handle is closed (via `with`) before the pipeline's temp
    # cleanup runs, so Windows file locking cannot block removal.
    with wav.open("rb") as handle:
        response = client.post(
            "/api/transcribe",
            files={"file": ("melody.wav", handle, "audio/wav")},
            data={"instrument": "guitar"},
        )
    assert response.status_code == 200, response.text
    data = response.json()
    assert data["job_id"]
    assert data["instrument"] == "guitar"
    assert data["time_signature"] == "4/4"
    assert 20 <= data["bpm"] <= 400
    assert isinstance(data["warnings"], list)
    validation = validate_alphatex(data["alphatex"])
    assert validation.valid, f"API returned invalid alphaTex: {validation.errors}"
    # basic-pitch detected at least one note (non-empty conversion path).
    assert re.search(r"\d+\.\d+\.\d+", data["alphatex"]), (
        "expected at least one fretted note in the alphaTex"
    )
    # Cleanup guarantee on the success path too.
    assert list(tmp_path.glob("score_ai_*")) == []


@pytest.mark.slow
def test_transcribe_url_end_to_end_with_mocked_download(
    tmp_path: Path, monkeypatch
) -> None:
    monkeypatch.setenv("TEMP_DIR", str(tmp_path))

    def _fake_download(url, workspace, **kwargs):
        return write_melody_wav(Path(workspace) / "yt_audio.webm", _MELODY)

    monkeypatch.setattr("app.main.download_audio", _fake_download)
    response = client.post(
        "/api/transcribe", data={"url": "https://www.bilibili.com/video/BV1xx"}
    )
    assert response.status_code == 200, response.text
    data = response.json()
    assert data["instrument"] == "guitar"  # default
    validation = validate_alphatex(data["alphatex"])
    assert validation.valid, f"API returned invalid alphaTex: {validation.errors}"
    assert re.search(r"\d+\.\d+\.\d+", data["alphatex"]), (
        "expected at least one fretted note in the alphaTex"
    )
    assert list(tmp_path.glob("score_ai_*")) == []


# --- Step 3.5: direct .mid/.midi upload (fast path, no ffmpeg/basic-pitch) ---


def _write_midi_file(path: Path, *, chords: bool = False) -> Path:
    """Write a small synthetic .mid file (C-major run or stacked chords)."""
    pm = pretty_midi.PrettyMIDI(initial_tempo=90, resolution=480)
    inst = pretty_midi.Instrument(program=25)
    spb = 60.0 / 90
    if chords:
        for beat in range(4):
            for pitch in (48, 55, 60):
                inst.notes.append(
                    pretty_midi.Note(
                        velocity=100, pitch=pitch,
                        start=beat * spb, end=(beat + 1) * spb,
                    )
                )
    else:
        for i, pitch in enumerate((60, 62, 64, 65)):
            inst.notes.append(
                pretty_midi.Note(
                    velocity=100, pitch=pitch,
                    start=i * spb, end=(i + 1) * spb,
                )
            )
    pm.instruments.append(inst)
    pm.write(str(path))
    return path


def test_midi_upload_skips_ffmpeg_and_basic_pitch(
    tmp_path: Path, monkeypatch
) -> None:
    monkeypatch.setenv("TEMP_DIR", str(tmp_path))

    def _must_not_run(*args, **kwargs):
        raise AssertionError("the .mid fast path must skip ffmpeg + basic-pitch")

    monkeypatch.setattr("app.main.normalize_to_wav", _must_not_run)
    monkeypatch.setattr("app.main.transcribe_wav", _must_not_run)

    mid = _write_midi_file(tmp_path / "melody.mid")
    with mid.open("rb") as handle:
        response = client.post(
            "/api/transcribe",
            files={"file": ("melody.mid", handle, "audio/midi")},
        )
    assert response.status_code == 200, response.text
    data = response.json()
    assert data["instrument"] == "guitar"  # defaults preserved
    assert data["time_signature"] == "4/4"
    validation = validate_alphatex(data["alphatex"])
    assert validation.valid, f"API returned invalid alphaTex: {validation.errors}"
    assert re.search(r"\d+\.\d+\.\d+", data["alphatex"]), (
        "expected at least one fretted note in the alphaTex"
    )
    # No 'mode' form field sent: backwards-compatible default 'full'.
    assert not any("Lead melody mode" in w for w in data["warnings"])
    # Cleanup guarantee identical to the audio path.
    assert list(tmp_path.glob("score_ai_*")) == []


def test_midi_upload_supports_lead_mode(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("TEMP_DIR", str(tmp_path))
    mid = _write_midi_file(tmp_path / "chords.mid", chords=True)
    with mid.open("rb") as handle:
        response = client.post(
            "/api/transcribe",
            files={"file": ("chords.mid", handle, "audio/midi")},
            data={"mode": "lead"},
        )
    assert response.status_code == 200, response.text
    data = response.json()
    assert any("Lead melody mode" in w for w in data["warnings"])
    body = data["alphatex"].split(".\n", 1)[1]
    assert "(" not in body  # clean single-note melody line, no chords
    validation = validate_alphatex(data["alphatex"])
    assert validation.valid, f"API returned invalid alphaTex: {validation.errors}"
    assert list(tmp_path.glob("score_ai_*")) == []


def test_corrupted_midi_returns_422(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("TEMP_DIR", str(tmp_path))
    response = client.post(
        "/api/transcribe",
        files={"file": ("broken.mid", b"this is definitely not a midi file", "audio/midi")},
    )
    assert response.status_code == 422
    assert response.json()["detail"]["code"] == "invalid_midi_file"
    assert list(tmp_path.glob("score_ai_*")) == []


def test_oversized_midi_returns_413(monkeypatch) -> None:
    monkeypatch.setenv("MAX_MIDI_UPLOAD_MB", "1")
    payload = b"x" * (1024 * 1024 + 100)
    response = client.post(
        "/api/transcribe",
        files={"file": ("big.mid", payload, "audio/midi")},
    )
    assert response.status_code == 413
    assert response.json()["detail"]["code"] == "midi_too_large"


def test_midi_upload_bypasses_overtone_suppression(
    tmp_path: Path, monkeypatch
) -> None:
    # A clean MIDI file with a deliberately soft octave voicing (C4 vel 100
    # + C5 vel 60): the .mid path must NOT run the basic-pitch overtone
    # filter, so both notes survive as a chord.
    monkeypatch.setenv("TEMP_DIR", str(tmp_path))
    pm = pretty_midi.PrettyMIDI(initial_tempo=90, resolution=480)
    inst = pretty_midi.Instrument(program=25)
    spb = 60.0 / 90
    inst.notes.append(
        pretty_midi.Note(velocity=100, pitch=60, start=0.0, end=spb)
    )
    inst.notes.append(
        pretty_midi.Note(velocity=60, pitch=72, start=0.001, end=spb)
    )
    pm.instruments.append(inst)
    mid = tmp_path / "octaves.mid"
    pm.write(str(mid))
    with mid.open("rb") as handle:
        response = client.post(
            "/api/transcribe",
            files={"file": ("octaves.mid", handle, "audio/midi")},
        )
    assert response.status_code == 200, response.text
    data = response.json()
    assert not any("harmonic overtones" in w for w in data["warnings"])
    assert "(" in data["alphatex"]  # the soft octave voicing is kept
    assert list(tmp_path.glob("score_ai_*")) == []


def test_oversized_duration_midi_returns_413(tmp_path: Path, monkeypatch) -> None:
    # A tiny MIDI file encoding a multi-hour timeline must be rejected with
    # 413 (audio_too_long) instead of hanging the converter.
    monkeypatch.setenv("TEMP_DIR", str(tmp_path))
    monkeypatch.setenv("MAX_AUDIO_DURATION_S", "1")
    pm = pretty_midi.PrettyMIDI(initial_tempo=90, resolution=480)
    inst = pretty_midi.Instrument(program=25)
    # 4 beats at 90 BPM ~= 2.7 s, over the 1 s cap.
    inst.notes.append(
        pretty_midi.Note(velocity=100, pitch=60, start=0.0, end=4 * 60.0 / 90)
    )
    pm.instruments.append(inst)
    mid = tmp_path / "long.mid"
    pm.write(str(mid))
    with mid.open("rb") as handle:
        response = client.post(
            "/api/transcribe",
            files={"file": ("long.mid", handle, "audio/midi")},
        )
    assert response.status_code == 413
    assert response.json()["detail"]["code"] == "audio_too_long"
    # Cleanup guarantee identical to every other failure path.
    assert list(tmp_path.glob("score_ai_*")) == []


# --- v2 Step 1: advanced transcription options ------------------------------

_OPTIONS_ENV_VARS = (
    "USE_AUDIO_BEAT_TRACKING",
    "OVERTONE_FILTER_ENABLED",
    "DROP_HIGH_OUT_OF_RANGE_NOTES",
    "MAX_GUITAR_FRET_AUDIO",
    "TRANSCRIPTION_BACKEND",
    "TRANSCRIPTION_PRESET",
    "ARRANGEMENT_MODE",
)


def test_transcribe_options_reflects_env(monkeypatch) -> None:
    monkeypatch.setenv("USE_AUDIO_BEAT_TRACKING", "false")
    monkeypatch.setenv("OVERTONE_FILTER_ENABLED", "false")
    monkeypatch.setenv("DROP_HIGH_OUT_OF_RANGE_NOTES", "false")
    monkeypatch.setenv("MAX_GUITAR_FRET_AUDIO", "12")
    monkeypatch.setenv("TRANSCRIPTION_BACKEND", "basic_pitch")
    monkeypatch.setenv("TRANSCRIPTION_PRESET", "clean")
    response = client.get("/api/transcribe-options")
    assert response.status_code == 200
    data = response.json()
    assert data["use_audio_beat_tracking"] is False
    assert data["overtone_filter_enabled"] is False
    assert data["drop_high_out_of_range_notes"] is False
    assert data["max_guitar_fret_audio"] == 12
    assert data["guitar_fret_min"] == 0
    assert data["guitar_fret_max"] == 22
    assert data["transcription_backend"] == "basic_pitch"
    assert data["transcription_preset"] == "clean"
    # Live registry contents (dynamic, no hardcoded drift).
    assert [b["id"] for b in data["transcription_backends"]] == ["basic_pitch"]
    assert data["transcription_backends"][0]["available"] is True
    assert data["transcription_backends"][0]["unavailable_reason"] is None
    assert [p["id"] for p in data["transcription_presets"]] == [
        "balanced",
        "clean",
        "sensitive",
    ]


def test_transcribe_options_defaults_when_env_unset(monkeypatch) -> None:
    for var in _OPTIONS_ENV_VARS:
        monkeypatch.delenv(var, raising=False)
    response = client.get("/api/transcribe-options")
    assert response.status_code == 200
    data = response.json()
    assert data["use_audio_beat_tracking"] is True
    assert data["overtone_filter_enabled"] is True
    assert data["drop_high_out_of_range_notes"] is True
    assert data["max_guitar_fret_audio"] == 22
    assert data["guitar_fret_min"] == 0
    assert data["guitar_fret_max"] == 22
    assert data["transcription_backend"] == "basic_pitch"
    assert data["transcription_preset"] == "balanced"
    assert [b["id"] for b in data["transcription_backends"]] == ["basic_pitch"]
    assert [p["id"] for p in data["transcription_presets"]] == [
        "balanced",
        "clean",
        "sensitive",
    ]


def _fake_conversion_result() -> ConversionResult:
    return ConversionResult(
        alphatex='\\title "Spy"\n\\tempo 90\n\\ts 4 4\n.\n3.5.4',
        bpm=90,
        warnings=[],
    )


def _stub_audio_pipeline(monkeypatch, captured: dict) -> None:
    """Stub ffmpeg + basic-pitch so the audio path runs without binaries."""

    def fake_normalize(input_path, workspace, **kwargs):
        return Path(workspace) / "fake.wav"

    def fake_enforce(wav_path, max_duration_s):
        return 1.0

    def fake_transcribe(wav_path, **kwargs):
        captured.update(kwargs)
        return _fake_conversion_result()

    monkeypatch.setattr("app.main.normalize_to_wav", fake_normalize)
    monkeypatch.setattr("app.main.enforce_duration_limit", fake_enforce)
    monkeypatch.setattr("app.main.transcribe_wav", fake_transcribe)


def test_advanced_options_forwarded_on_audio_path(
    tmp_path: Path, monkeypatch
) -> None:
    captured: dict = {}
    _stub_audio_pipeline(monkeypatch, captured)
    response = client.post(
        "/api/transcribe",
        files={"file": ("song.wav", b"xx", "audio/wav")},
        data={
            "use_audio_beat_tracking": "false",
            "overtone_filter_enabled": "true",
            "drop_high_out_of_range_notes": "false",
            "max_guitar_fret_audio": "12",
        },
    )
    assert response.status_code == 200, response.text
    assert captured["use_audio_beat_tracking"] is False
    assert captured["overtone_filter_enabled"] is True
    assert captured["drop_high_out_of_range_notes"] is False
    assert captured["max_guitar_fret_audio"] == 12
    # Standard fields still flow through untouched.
    assert captured["instrument"] == "guitar"
    assert captured["quantize"] == "16th"


def test_advanced_options_omitted_fields_are_none(
    tmp_path: Path, monkeypatch
) -> None:
    # Backwards compatibility: a request without any advanced fields must
    # resolve every override to None (server defaults).
    captured: dict = {}
    _stub_audio_pipeline(monkeypatch, captured)
    response = client.post(
        "/api/transcribe",
        files={"file": ("song.wav", b"xx", "audio/wav")},
    )
    assert response.status_code == 200, response.text
    assert captured["use_audio_beat_tracking"] is None
    assert captured["overtone_filter_enabled"] is None
    assert captured["drop_high_out_of_range_notes"] is None
    assert captured["max_guitar_fret_audio"] is None
    assert captured["transcription_backend"] is None
    assert captured["transcription_preset"] is None


def test_advanced_options_empty_fields_are_none(
    tmp_path: Path, monkeypatch
) -> None:
    # Omitted, empty (""), and whitespace-only fields all mean "unset".
    captured: dict = {}
    _stub_audio_pipeline(monkeypatch, captured)
    response = client.post(
        "/api/transcribe",
        files={"file": ("song.wav", b"xx", "audio/wav")},
        data={
            "use_audio_beat_tracking": "",
            "overtone_filter_enabled": "   ",
            "drop_high_out_of_range_notes": "",
            "max_guitar_fret_audio": " ",
            "transcription_backend": "  ",
            "transcription_preset": "",
        },
    )
    assert response.status_code == 200, response.text
    assert captured["use_audio_beat_tracking"] is None
    assert captured["overtone_filter_enabled"] is None
    assert captured["drop_high_out_of_range_notes"] is None
    assert captured["max_guitar_fret_audio"] is None
    assert captured["transcription_backend"] is None
    assert captured["transcription_preset"] is None


def test_rejects_invalid_use_audio_beat_tracking() -> None:
    response = client.post(
        "/api/transcribe",
        files={"file": ("a.wav", b"xx", "audio/wav")},
        data={"use_audio_beat_tracking": "maybe"},
    )
    assert response.status_code == 422
    assert response.json()["detail"]["code"] == "invalid_use_audio_beat_tracking"


def test_rejects_invalid_overtone_filter_enabled() -> None:
    response = client.post(
        "/api/transcribe",
        files={"file": ("a.wav", b"xx", "audio/wav")},
        data={"overtone_filter_enabled": "banana"},
    )
    assert response.status_code == 422
    assert response.json()["detail"]["code"] == "invalid_overtone_filter_enabled"


def test_rejects_invalid_drop_high_out_of_range_notes() -> None:
    response = client.post(
        "/api/transcribe",
        files={"file": ("a.wav", b"xx", "audio/wav")},
        data={"drop_high_out_of_range_notes": "yes please"},
    )
    assert response.status_code == 422
    assert (
        response.json()["detail"]["code"] == "invalid_drop_high_out_of_range_notes"
    )


def test_rejects_non_integer_max_guitar_fret() -> None:
    response = client.post(
        "/api/transcribe",
        files={"file": ("a.wav", b"xx", "audio/wav")},
        data={"max_guitar_fret_audio": "abc"},
    )
    assert response.status_code == 422
    assert response.json()["detail"]["code"] == "invalid_max_guitar_fret_audio"


@pytest.mark.parametrize("fret", ["-1", "23", "25", "99"])
def test_rejects_out_of_range_max_guitar_fret(fret: str) -> None:
    response = client.post(
        "/api/transcribe",
        files={"file": ("a.wav", b"xx", "audio/wav")},
        data={"max_guitar_fret_audio": fret},
    )
    assert response.status_code == 422
    assert response.json()["detail"]["code"] == "invalid_max_guitar_fret_audio"


@pytest.mark.parametrize("fret", ["0", "12", "22"])
def test_accepts_boundary_max_guitar_fret(
    tmp_path: Path, monkeypatch, fret: str
) -> None:
    captured: dict = {}
    _stub_audio_pipeline(monkeypatch, captured)
    response = client.post(
        "/api/transcribe",
        files={"file": ("song.wav", b"xx", "audio/wav")},
        data={"max_guitar_fret_audio": fret},
    )
    assert response.status_code == 200, response.text
    assert captured["max_guitar_fret_audio"] == int(fret)


def test_midi_upload_ignores_advanced_options_with_warning(
    tmp_path: Path, monkeypatch
) -> None:
    # The .mid/.midi fast path must ignore every valid override (its own
    # fixed conversion behavior stays intact) and append a warning naming
    # the ignored fields.
    import app.main as app_main

    monkeypatch.setenv("TEMP_DIR", str(tmp_path))
    captured: dict = {}
    real_convert = app_main.convert_midi_to_validated_alphatex

    def spy(*args, **kwargs):
        captured.update(kwargs)
        return real_convert(*args, **kwargs)

    monkeypatch.setattr("app.main.convert_midi_to_validated_alphatex", spy)
    mid = _write_midi_file(tmp_path / "melody.mid")
    with mid.open("rb") as handle:
        response = client.post(
            "/api/transcribe",
            files={"file": ("melody.mid", handle, "audio/midi")},
            data={
                "use_audio_beat_tracking": "false",
                "overtone_filter_enabled": "true",
                "drop_high_out_of_range_notes": "false",
                "max_guitar_fret_audio": "12",
                "transcription_backend": "basic_pitch",
                "transcription_preset": "clean",
            },
        )
    assert response.status_code == 200, response.text
    data = response.json()
    # MIDI fast-path conversion flags are unchanged by the overrides.
    assert captured.get("overtone_filter_enabled") is False
    assert captured.get("drop_high_out_of_range") is False
    assert captured.get("max_fret_audio") is None
    assert any(
        "Advanced transcription options" in w and "ignored" in w
        for w in data["warnings"]
    )
    assert list(tmp_path.glob("score_ai_*")) == []


def test_midi_upload_without_overrides_appends_no_ignore_warning(
    tmp_path: Path, monkeypatch
) -> None:
    monkeypatch.setenv("TEMP_DIR", str(tmp_path))
    mid = _write_midi_file(tmp_path / "melody.mid")
    with mid.open("rb") as handle:
        response = client.post(
            "/api/transcribe",
            files={"file": ("melody.mid", handle, "audio/midi")},
        )
    assert response.status_code == 200, response.text
    data = response.json()
    assert not any("Advanced transcription options" in w for w in data["warnings"])
    assert list(tmp_path.glob("score_ai_*")) == []


# --- v2 Step 2: transcription backend + preset API wiring ----------------------


def test_rejects_unknown_transcription_backend() -> None:
    response = client.post(
        "/api/transcribe",
        files={"file": ("a.wav", b"xx", "audio/wav")},
        data={"transcription_backend": "neural_db"},
    )
    assert response.status_code == 422
    assert response.json()["detail"]["code"] == "invalid_transcription_backend"
    assert "neural_db" in response.json()["detail"]["message"]


def test_rejects_unknown_transcription_preset() -> None:
    response = client.post(
        "/api/transcribe",
        files={"file": ("a.wav", b"xx", "audio/wav")},
        data={"transcription_preset": "turbo"},
    )
    assert response.status_code == 422
    assert response.json()["detail"]["code"] == "invalid_transcription_preset"
    assert "turbo" in response.json()["detail"]["message"]


def test_rejects_unavailable_transcription_backend(monkeypatch) -> None:
    from app.services.transcription_backends import BasicPitchOnnxBackend

    monkeypatch.setattr(
        BasicPitchOnnxBackend,
        "availability",
        lambda self: (False, "model missing in this test"),
    )
    response = client.post(
        "/api/transcribe",
        files={"file": ("a.wav", b"xx", "audio/wav")},
        data={"transcription_backend": "basic_pitch"},
    )
    assert response.status_code == 422
    detail = response.json()["detail"]
    assert detail["code"] == "transcription_backend_unavailable"
    assert "model missing in this test" in detail["message"]


def test_rejects_unknown_server_default_backend(monkeypatch) -> None:
    # A misconfigured TRANSCRIPTION_BACKEND env fails loudly on every
    # request (even without a request-level override) instead of silently
    # falling back.
    monkeypatch.setenv("TRANSCRIPTION_BACKEND", "ghost_engine")
    response = client.post(
        "/api/transcribe",
        files={"file": ("a.wav", b"xx", "audio/wav")},
    )
    assert response.status_code == 422
    assert response.json()["detail"]["code"] == "invalid_transcription_backend"


def test_rejects_unknown_server_default_preset(monkeypatch) -> None:
    monkeypatch.setenv("TRANSCRIPTION_PRESET", "ghost_preset")
    response = client.post(
        "/api/transcribe",
        files={"file": ("a.wav", b"xx", "audio/wav")},
    )
    assert response.status_code == 422
    assert response.json()["detail"]["code"] == "invalid_transcription_preset"


def test_transcription_backend_and_preset_forwarded_on_audio_path(
    tmp_path: Path, monkeypatch
) -> None:
    captured: dict = {}
    _stub_audio_pipeline(monkeypatch, captured)
    response = client.post(
        "/api/transcribe",
        files={"file": ("song.wav", b"xx", "audio/wav")},
        data={
            "transcription_backend": "basic_pitch",
            "transcription_preset": "clean",
        },
    )
    assert response.status_code == 200, response.text
    assert captured["transcription_backend"] == "basic_pitch"
    assert captured["transcription_preset"] == "clean"


def test_explicit_default_backend_and_preset_forwarded_on_audio_path(
    tmp_path: Path, monkeypatch
) -> None:
    # Explicitly sending the default ids is allowed (validated like any
    # other value and forwarded; behavior identical to omitting them).
    captured: dict = {}
    _stub_audio_pipeline(monkeypatch, captured)
    response = client.post(
        "/api/transcribe",
        files={"file": ("song.wav", b"xx", "audio/wav")},
        data={
            "transcription_backend": "basic_pitch",
            "transcription_preset": "balanced",
        },
    )
    assert response.status_code == 200, response.text
    assert captured["transcription_backend"] == "basic_pitch"
    assert captured["transcription_preset"] == "balanced"


def test_transcribe_options_safe_with_typoed_env_defaults(monkeypatch) -> None:
    # A typo'd server default must NOT crash the options endpoint: the raw
    # default is echoed honestly and the registry listing stays intact
    # (POST /api/transcribe is the one that fails loudly with 422).
    monkeypatch.setenv("TRANSCRIPTION_BACKEND", "ghost_engine")
    monkeypatch.setenv("TRANSCRIPTION_PRESET", "ghost_preset")
    response = client.get("/api/transcribe-options")
    assert response.status_code == 200
    data = response.json()
    assert data["transcription_backend"] == "ghost_engine"
    assert data["transcription_preset"] == "ghost_preset"
    assert [b["id"] for b in data["transcription_backends"]] == ["basic_pitch"]
    assert [p["id"] for p in data["transcription_presets"]] == [
        "balanced",
        "clean",
        "sensitive",
    ]


def test_transcribe_options_reports_unavailable_backend_honestly(
    monkeypatch,
) -> None:
    # The endpoint must report available=false with the reason even though
    # the frontend UI hides unavailable engines from the selector.
    from app.services.transcription_backends import BasicPitchOnnxBackend

    monkeypatch.setattr(
        BasicPitchOnnxBackend,
        "availability",
        lambda self: (False, "model missing in this test"),
    )
    data = client.get("/api/transcribe-options").json()
    entry = data["transcription_backends"][0]
    assert entry["id"] == "basic_pitch"
    assert entry["available"] is False
    assert entry["unavailable_reason"] == "model missing in this test"


# --- v3.2: arrangement mode (playable / faithful) ------------------------------


def test_arrangement_mode_forwarded_on_audio_path(tmp_path, monkeypatch) -> None:
    captured: dict = {}
    _stub_audio_pipeline(monkeypatch, captured)
    response = client.post(
        "/api/transcribe",
        files={"file": ("song.wav", b"xx", "audio/wav")},
        data={"arrangement_mode": "faithful"},
    )
    assert response.status_code == 200, response.text
    assert captured["arrangement_mode"] == "faithful"
    # Standard fields still flow through untouched.
    assert captured["instrument"] == "guitar"


def test_arrangement_mode_omitted_is_none(tmp_path, monkeypatch) -> None:
    # Omitted field = server default (transcribe_wav resolves ARRANGEMENT_MODE).
    captured: dict = {}
    _stub_audio_pipeline(monkeypatch, captured)
    response = client.post(
        "/api/transcribe",
        files={"file": ("song.wav", b"xx", "audio/wav")},
    )
    assert response.status_code == 200, response.text
    assert captured["arrangement_mode"] is None


def test_arrangement_mode_empty_field_is_none(tmp_path, monkeypatch) -> None:
    # Omitted, empty (""), and whitespace-only fields all mean "unset".
    captured: dict = {}
    _stub_audio_pipeline(monkeypatch, captured)
    response = client.post(
        "/api/transcribe",
        files={"file": ("song.wav", b"xx", "audio/wav")},
        data={"arrangement_mode": "   "},
    )
    assert response.status_code == 200, response.text
    assert captured["arrangement_mode"] is None


def test_arrangement_mode_invalid_value_returns_422(tmp_path, monkeypatch) -> None:
    response = client.post(
        "/api/transcribe",
        files={"file": ("song.wav", b"xx", "audio/wav")},
        data={"arrangement_mode": "jazzy"},
    )
    assert response.status_code == 422
    assert response.json()["detail"]["code"] == "invalid_arrangement_mode"


def test_transcribe_options_include_arrangement_mode(monkeypatch) -> None:
    data = client.get("/api/transcribe-options").json()
    assert data["arrangement_mode"] == "playable"  # audio-path default
    monkeypatch.setenv("ARRANGEMENT_MODE", "faithful")
    data = client.get("/api/transcribe-options").json()
    assert data["arrangement_mode"] == "faithful"


def test_midi_upload_arrangement_default_faithful_override_honored(
    tmp_path, monkeypatch
) -> None:
    # The .mid/.midi fast path defaults to the faithful (historical)
    # arrangement, but an explicit arrangement_mode override is honored
    # (opt-in) -- unlike the other audio-path-only advanced options.
    import app.main as app_main

    monkeypatch.setenv("TEMP_DIR", str(tmp_path))
    captured: dict = {}
    real_convert = app_main.convert_midi_to_validated_alphatex

    def spy(*args, **kwargs):
        captured.update(kwargs)
        return real_convert(*args, **kwargs)

    monkeypatch.setattr("app.main.convert_midi_to_validated_alphatex", spy)
    mid = _write_midi_file(tmp_path / "melody.mid")
    with mid.open("rb") as handle:
        default = client.post(
            "/api/transcribe",
            files={"file": ("melody.mid", handle, "audio/midi")},
        )
    assert default.status_code == 200, default.text
    assert captured.get("arrangement") == "faithful"
    assert not any(
        "arrangement_mode" in w for w in default.json()["warnings"]
    )
    with mid.open("rb") as handle:
        opted_in = client.post(
            "/api/transcribe",
            files={"file": ("melody.mid", handle, "audio/midi")},
            data={"arrangement_mode": "playable"},
        )
    assert opted_in.status_code == 200, opted_in.text
    assert captured.get("arrangement") == "playable"
    assert not any(
        "arrangement_mode" in w and "ignored" in w
        for w in opted_in.json()["warnings"]
    )




def test_transcribe_options_arrangement_mode_typo_is_echoed(monkeypatch) -> None:
    # A typo'd ARRANGEMENT_MODE default is echoed honestly by the options
    # endpoint (GET stays usable) and fails loudly with 422 on POST,
    # matching the TRANSCRIPTION_BACKEND/PRESET convention.
    monkeypatch.setenv("ARRANGEMENT_MODE", "jazzy")
    data = client.get("/api/transcribe-options").json()
    assert data["arrangement_mode"] == "jazzy"
