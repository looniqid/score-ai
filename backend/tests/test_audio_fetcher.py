"""Unit tests for app.services.audio_fetcher (Step 3.1).

ffmpeg-dependent tests run the real binary (verified present on this
machine); yt-dlp is always mocked so no network is ever touched.
"""

import shutil
import wave
from pathlib import Path

import pytest
from conftest import write_wav

from app.services.audio_fetcher import (
    ALLOWED_MIDI_EXTENSIONS,
    AudioFetchError,
    AudioTooLongError,
    FFmpegUnavailableError,
    UnsupportedAudioFormatError,
    download_audio,
    enforce_duration_limit,
    is_midi_filename,
    normalize_to_wav,
    save_upload,
)


# --- save_upload ---------------------------------------------------------


def test_save_upload_rejects_unsupported_extension(tmp_path: Path) -> None:
    with pytest.raises(UnsupportedAudioFormatError, match="Unsupported file format"):
        save_upload(b"data", "song.txt", tmp_path)


def test_save_upload_rejects_extensionless_file(tmp_path: Path) -> None:
    with pytest.raises(UnsupportedAudioFormatError):
        save_upload(b"data", "song", tmp_path)


def test_save_upload_writes_file_with_normalized_extension(tmp_path: Path) -> None:
    path = save_upload(b"abc", "song.MP3", tmp_path)
    assert path.name == "input.mp3"
    assert path.read_bytes() == b"abc"


def test_save_upload_accepts_midi_extensions(tmp_path: Path) -> None:
    # Direct .mid/.midi uploads are persisted like audio uploads (the fast
    # path that skips ffmpeg + basic-pitch starts from these files).
    path = save_upload(b"MThd", "song.mid", tmp_path)
    assert path.name == "input.mid"
    assert path.read_bytes() == b"MThd"
    path = save_upload(b"MThd", "song.MIDI", tmp_path)
    assert path.name == "input.midi"


def test_is_midi_filename() -> None:
    assert is_midi_filename("song.mid")
    assert is_midi_filename("song.MIDI")
    assert is_midi_filename("song.midi")
    assert not is_midi_filename("song.wav")
    assert not is_midi_filename("song")
    assert not is_midi_filename("")
    assert ALLOWED_MIDI_EXTENSIONS == frozenset({".mid", ".midi"})


# --- normalize_to_wav (ffmpeg) -------------------------------------------


def test_normalize_to_wav_raises_clear_error_without_ffmpeg(
    tmp_path: Path, monkeypatch
) -> None:
    monkeypatch.setattr(shutil, "which", lambda name: None)
    with pytest.raises(FFmpegUnavailableError, match="ffmpeg is required"):
        normalize_to_wav(tmp_path / "x.wav", tmp_path)


@pytest.mark.slow
def test_normalize_to_wav_downmixes_to_mono_22050(tmp_path: Path) -> None:
    stereo = write_wav(
        tmp_path / "input.wav", duration_s=1.0, sample_rate=44100, channels=2
    )
    wav = normalize_to_wav(stereo, tmp_path)
    assert wav.name == "audio.wav"
    with wave.open(str(wav), "rb") as handle:
        assert handle.getnchannels() == 1
        assert handle.getframerate() == 22050
        assert handle.getsampwidth() == 2


@pytest.mark.slow
def test_normalize_to_wav_reports_ffmpeg_failure(tmp_path: Path) -> None:
    bad = tmp_path / "input.wav"
    bad.write_bytes(b"this is not audio at all")
    with pytest.raises(AudioFetchError, match="ffmpeg failed to convert"):
        normalize_to_wav(bad, tmp_path)


@pytest.mark.slow
def test_normalize_to_wav_truncates_output_duration(tmp_path: Path) -> None:
    from app.services.audio_fetcher import probe_duration_wav

    source = write_wav(tmp_path / "input.wav", duration_s=2.0)
    # -t is applied as max_duration_s + 1 -> 1s of output for a 2s input.
    wav = normalize_to_wav(source, tmp_path, max_duration_s=0.2)
    assert probe_duration_wav(wav) == pytest.approx(1.0, abs=0.1)


# --- duration guard -------------------------------------------------------


def test_enforce_duration_limit(tmp_path: Path) -> None:
    long_wav = write_wav(tmp_path / "long.wav", duration_s=2.0)
    assert enforce_duration_limit(long_wav, 5.0) == pytest.approx(2.0, abs=0.1)
    with pytest.raises(AudioTooLongError, match="exceeding"):
        enforce_duration_limit(long_wav, 1.0)


# --- download_audio (yt-dlp mocked) ---------------------------------------


class _FakeYoutubeDL:
    """Fake yt-dlp used for both the metadata probe and the download."""

    probe_error: bool = False
    download_error: bool = False
    write_file: bool = True
    info: dict = {"duration": 120, "is_live": False}

    def __init__(self, options: dict) -> None:
        self.options = options

    def __enter__(self) -> "_FakeYoutubeDL":
        return self

    def __exit__(self, *args) -> bool:
        return False

    def extract_info(self, url, download: bool = False):
        if _FakeYoutubeDL.probe_error:
            raise RuntimeError("network unreachable")
        return dict(_FakeYoutubeDL.info)

    def download(self, urls) -> int:
        if _FakeYoutubeDL.download_error:
            raise RuntimeError("connection reset")
        if _FakeYoutubeDL.write_file:
            output = Path(self.options["outtmpl"].replace("%(ext)s", "webm"))
            output.write_bytes(b"fake audio bytes")
        return 0


def _use_fake_ydl(monkeypatch) -> None:
    import yt_dlp

    monkeypatch.setattr(yt_dlp, "YoutubeDL", _FakeYoutubeDL)


def test_download_audio_rejects_non_http_urls(tmp_path: Path) -> None:
    for bad in ("file:///etc/passwd", "ftp://example.com/a", "javascript:alert(1)", "not a url"):
        with pytest.raises(AudioFetchError, match="Only http"):
            download_audio(bad, tmp_path)


def test_download_audio_rejects_live_streams(tmp_path: Path, monkeypatch) -> None:
    _use_fake_ydl(monkeypatch)
    monkeypatch.setattr(_FakeYoutubeDL, "info", {"is_live": True})
    with pytest.raises(AudioFetchError, match="Live streams"):
        download_audio("https://example.com/video", tmp_path)


def test_download_audio_rejects_playlists(tmp_path: Path, monkeypatch) -> None:
    _use_fake_ydl(monkeypatch)
    monkeypatch.setattr(
        _FakeYoutubeDL, "info", {"_type": "playlist", "entries": [{"id": "a"}]}
    )
    with pytest.raises(AudioFetchError, match="Playlists are not supported"):
        download_audio("https://example.com/playlist", tmp_path)


def test_download_audio_rejects_overlong_videos_before_downloading(
    tmp_path: Path, monkeypatch
) -> None:
    _use_fake_ydl(monkeypatch)
    monkeypatch.setattr(_FakeYoutubeDL, "info", {"duration": 600, "is_live": False})
    monkeypatch.setattr(_FakeYoutubeDL, "write_file", False)
    with pytest.raises(AudioTooLongError, match="exceeding"):
        download_audio("https://example.com/video", tmp_path, max_duration_s=300)
    assert not list(tmp_path.iterdir())  # nothing was downloaded


def test_download_audio_probe_failure_wraps_error(tmp_path: Path, monkeypatch) -> None:
    _use_fake_ydl(monkeypatch)
    monkeypatch.setattr(_FakeYoutubeDL, "probe_error", True)
    with pytest.raises(AudioFetchError, match="Could not inspect"):
        download_audio("https://example.com/video", tmp_path)


def test_download_audio_download_failure_wraps_error(
    tmp_path: Path, monkeypatch
) -> None:
    _use_fake_ydl(monkeypatch)
    monkeypatch.setattr(_FakeYoutubeDL, "download_error", True)
    with pytest.raises(AudioFetchError, match="Could not download audio"):
        download_audio("https://example.com/video", tmp_path)


def test_download_audio_success_returns_actual_file(tmp_path: Path, monkeypatch) -> None:
    _use_fake_ydl(monkeypatch)
    path = download_audio("https://example.com/video", tmp_path)
    assert path.name == "yt_audio.webm"
    assert path.read_bytes() == b"fake audio bytes"


def test_download_audio_without_output_fails(tmp_path: Path, monkeypatch) -> None:
    _use_fake_ydl(monkeypatch)
    monkeypatch.setattr(_FakeYoutubeDL, "write_file", False)
    with pytest.raises(AudioFetchError, match="no audio file"):
        download_audio("https://example.com/video", tmp_path)


def test_download_audio_uses_safe_ydl_options(tmp_path: Path, monkeypatch) -> None:
    seen: list[dict] = []

    class _RecordingYoutubeDL(_FakeYoutubeDL):
        def __init__(self, options: dict) -> None:
            super().__init__(options)
            seen.append(options)

    import yt_dlp

    monkeypatch.setattr(yt_dlp, "YoutubeDL", _RecordingYoutubeDL)
    download_audio("https://example.com/video", tmp_path)
    assert all(options["noplaylist"] for options in seen)
    assert all(options["socket_timeout"] > 0 for options in seen)
    assert all(options["max_filesize"] > 0 for options in seen)
    assert seen[0].get("skip_download") is True  # the metadata probe
