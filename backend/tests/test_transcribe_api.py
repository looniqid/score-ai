"""Tests for POST /api/transcribe (Step 3.1) plus Step 1 endpoint regressions.

Fast tests mock yt-dlp / the transcriber; the marked ``slow`` tests run
the real ffmpeg + basic-pitch ONNX pipeline on a small synthetic WAV.
"""

import re
import shutil
from pathlib import Path

import pytest
from conftest import write_melody_wav, write_wav
from fastapi.testclient import TestClient

from app.main import app
from app.services.alphatex_validator import validate_alphatex
from app.services.audio_fetcher import AudioFetchError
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

    monkeypatch.setattr("app.main.transcribe_wav", _raise_value_error)
    wav = write_wav(tmp_path / "s.wav", duration_s=0.3, frequencies=(440.0,))
    response = client.post(
        "/api/transcribe",
        files={"file": ("s.wav", wav.read_bytes(), "audio/wav")},
        data={"time_signature": "not-a-ts"},
    )
    assert response.status_code == 422
    assert response.json()["detail"]["code"] == "invalid_parameter"


def test_transcription_internal_failure_returns_500(tmp_path: Path, monkeypatch) -> None:
    def _raise_transcription_error(*args, **kwargs):
        raise TranscriptionError("boom")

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
