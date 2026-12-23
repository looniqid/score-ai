"""Tests for the v3.1 piano-roll note re-entry path.

Covers the converter's ``notes`` cutpoint capture, the ``skip_cleanup``
no-double-filtering guarantee (a hand-added quiet/short note must survive
verbatim), and the two new endpoints ``POST /api/notes-to-alphatex`` and
``POST /api/notes-to-midi`` (velocity-preserving export), plus the
additive ``notes`` / ``duration_s`` fields on ``POST /api/transcribe``.
All tests are fast (no ffmpeg, no basic-pitch).
"""

import re
from io import BytesIO
from pathlib import Path

import pretty_midi
import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from app.main import app
from app.schemas import TranscribeNote
from app.services.alphatex_validator import validate_alphatex
from app.services.midi_to_alphatex import (
    ConversionResult,
    TranscribedNote,
    convert_midi_to_alphatex,
)
from app.services.transcriber import convert_midi_to_validated_alphatex

client = TestClient(app)


def _make_midi(
    spec: list[tuple[float, float, int, int]], bpm: int = 120, program: int = 25
) -> pretty_midi.PrettyMIDI:
    """Build a PrettyMIDI from (start_s, end_s, pitch, velocity) tuples."""
    pm = pretty_midi.PrettyMIDI(initial_tempo=bpm, resolution=480)
    instrument = pretty_midi.Instrument(program=program, is_drum=False)
    for start, end, pitch, velocity in spec:
        instrument.notes.append(
            pretty_midi.Note(velocity=velocity, pitch=pitch, start=start, end=end)
        )
    pm.instruments.append(instrument)
    return pm


def _convert_and_validate(midi, **kwargs):
    result = convert_midi_to_alphatex(midi, **kwargs)
    validation = validate_alphatex(result.alphatex)
    assert validation.valid, f"converter output invalid: {validation.errors}"
    return result


def _note_payload(**overrides) -> dict:
    note = {"pitch": 60, "start_s": 0.0, "end_s": 0.5, "velocity": 100}
    note.update(overrides)
    return note


# --- converter: notes cutpoint + skip_cleanup ------------------------------


def test_notes_cutpoint_excludes_filtered_notes() -> None:
    # One solid note, one 20 ms ghost (dropped by min duration), and one
    # fragment 40 ms after a same-pitch note (merged by the same-pitch rule).
    midi = _make_midi(
        [
            (0.0, 0.5, 60, 100),
            (0.0, 0.02, 67, 100),  # ghost
            (0.0, 0.1, 64, 100),
            (0.14, 0.3, 64, 90),  # fragment merged into the note above
        ]
    )
    result = _convert_and_validate(midi, bpm=120)
    pitches = [n.pitch for n in result.notes]
    assert pitches == [60, 64]  # ghost dropped, fragments merged
    assert result.duration_s == pytest.approx(0.5)


def test_empty_midi_notes_cutpoint_is_empty() -> None:
    result = _convert_and_validate(pretty_midi.PrettyMIDI(), bpm=120)
    assert result.notes == []
    assert result.duration_s == 0.0


def test_skip_cleanup_preserves_quiet_short_note() -> None:
    # The piano-roll re-entry guarantee: a hand-added velocity-1, 20 ms note
    # (below both the default ghost duration and velocity filters) must
    # survive verbatim -- no silent double filtering. It sits at a
    # NON-overlapping timestamp inside the guitar range so its survival
    # proves stages 2-7 were really skipped, not masked by chord voice
    # selection or tie handling.
    midi = _make_midi([(0.0, 0.5, 60, 100), (0.6, 0.62, 67, 1)])
    result = _convert_and_validate(midi, bpm=120, skip_cleanup=True)
    assert [n.pitch for n in result.notes] == [60, 67]
    assert not any("ghost" in w or "velocity below" in w for w in result.warnings)
    # It also reaches the score: pitch 67 = fret 3 on string 1.
    assert "3.1" in result.alphatex


def test_skip_cleanup_false_still_filters() -> None:
    midi = _make_midi([(0.0, 0.5, 60, 100), (0.6, 0.62, 67, 1)])
    result = _convert_and_validate(midi, bpm=120, skip_cleanup=False)
    assert [n.pitch for n in result.notes] == [60]
    assert any("ghost" in w for w in result.warnings)
    assert "3.1" not in result.alphatex


def test_validated_service_round_trip_survives_velocity_env() -> None:
    # Service level: even with the env MIN_NOTE_VELOCITY default of 20 (and
    # any env overtone/drop toggles), skip_cleanup keeps quiet notes alive
    # through conversion AND validation.
    midi = _make_midi([(0.0, 0.5, 60, 100), (0.6, 0.62, 67, 1)])
    result = convert_midi_to_validated_alphatex(
        midi,
        bpm=120,
        overtone_filter_enabled=False,
        drop_high_out_of_range=False,
        skip_cleanup=True,
    )
    assert [n.pitch for n in result.notes] == [60, 67]
    assert "3.1" in result.alphatex


def test_notes_to_alphatex_conversion_is_deterministic() -> None:
    notes = [
        (0.0, 0.5, 60, 100),
        (0.5, 1.0, 64, 80),
        (1.0, 1.5, 67, 90),
    ]
    outputs = [
        convert_midi_to_alphatex(_make_midi(notes), bpm=120, skip_cleanup=True).alphatex
        for _ in range(2)
    ]
    assert outputs[0] == outputs[1]


# --- schemas: note validation ----------------------------------------------


def test_note_schema_rejects_bad_pitch_velocity_and_order() -> None:
    with pytest.raises(ValidationError):
        TranscribeNote(pitch=128, start_s=0.0, end_s=0.1, velocity=64)
    with pytest.raises(ValidationError):
        TranscribeNote(pitch=60, start_s=0.0, end_s=0.1, velocity=0)
    with pytest.raises(ValidationError):
        TranscribeNote(pitch=60, start_s=0.1, end_s=0.1, velocity=64)
    with pytest.raises(ValidationError):
        TranscribeNote(pitch=60, start_s=0.2, end_s=0.1, velocity=64)
    with pytest.raises(ValidationError):
        TranscribeNote(pitch=60, start_s=-1.0, end_s=0.1, velocity=64)


def test_note_schema_rejects_non_finite_times() -> None:
    with pytest.raises(ValidationError):
        TranscribeNote(pitch=60, start_s=float("nan"), end_s=0.1, velocity=64)
    with pytest.raises(ValidationError):
        TranscribeNote(pitch=60, start_s=0.0, end_s=float("inf"), velocity=64)


# --- POST /api/notes-to-alphatex -------------------------------------------


def test_notes_to_alphatex_returns_validated_tex() -> None:
    response = client.post(
        "/api/notes-to-alphatex",
        json={
            "title": "Roll Test",
            "tempo_bpm": 120,
            "time_signature": "4/4",
            "instrument": "guitar",
            "quantize": "16th",
            "notes": [
                _note_payload(),
                _note_payload(pitch=64, start_s=0.5, end_s=1.0, velocity=80),
            ],
        },
    )
    assert response.status_code == 200, response.text
    data = response.json()
    validation = validate_alphatex(data["alphatex"])
    assert validation.valid, validation.errors
    assert data["bpm"] == 120
    assert data["time_signature"] == "4/4"
    assert data["instrument"] == "guitar"
    assert "\\tempo 120" in data["alphatex"]
    assert "\\title \"Roll Test\"" in data["alphatex"]
    assert re.search(r"\d+\.\d+\.\d+", data["alphatex"])


def test_notes_to_alphatex_preserves_quiet_note_by_default() -> None:
    # skip_cleanup defaults to True: a velocity-1, 20 ms hand-added note at a
    # non-overlapping timestamp (in guitar range) must survive the endpoint
    # and be visible in the tab as 3.1.
    response = client.post(
        "/api/notes-to-alphatex",
        json={
            "tempo_bpm": 120,
            "notes": [
                _note_payload(),
                _note_payload(
                    pitch=67, start_s=0.6, end_s=0.62, velocity=1
                ),
            ],
        },
    )
    assert response.status_code == 200, response.text
    data = response.json()
    assert "3.1" in data["alphatex"]
    assert not any("ghost" in w for w in data["warnings"])


def test_notes_to_alphatex_opt_in_cleanup_filters() -> None:
    response = client.post(
        "/api/notes-to-alphatex",
        json={
            "tempo_bpm": 120,
            "skip_cleanup": False,
            "notes": [
                _note_payload(),
                _note_payload(
                    pitch=67, start_s=0.6, end_s=0.62, velocity=1
                ),
            ],
        },
    )
    assert response.status_code == 200, response.text
    data = response.json()
    assert "3.1" not in data["alphatex"]
    assert any("ghost" in w for w in data["warnings"])


def test_notes_to_alphatex_rejects_invalid_notes() -> None:
    cases = [
        _note_payload(pitch=128),
        _note_payload(pitch=-1),
        _note_payload(velocity=0),
        _note_payload(velocity=128),
        _note_payload(end_s=0.0),  # end_s == start_s
        _note_payload(start_s=0.6),  # end_s < start_s
    ]
    for bad in cases:
        response = client.post(
            "/api/notes-to-alphatex", json={"tempo_bpm": 120, "notes": [bad]}
        )
        assert response.status_code == 422, (bad, response.text)


def test_notes_to_alphatex_rejects_invalid_parameters() -> None:
    base = {"tempo_bpm": 120, "notes": [_note_payload()]}
    for field, value, code in (
        ("instrument", "banjo", "invalid_instrument"),
        ("quantize", "32nd", "invalid_quantize"),
        ("mode", "banjo", "invalid_mode"),
        ("tempo_bpm", 500, "invalid_bpm"),
    ):
        payload = dict(base)
        payload[field] = value
        response = client.post("/api/notes-to-alphatex", json=payload)
        assert response.status_code == 422, (field, response.text)
        assert response.json()["detail"]["code"] == code
    # Invalid time signature surfaces through the converter's ValueError
    # handler (invalid_parameter).
    payload = dict(base)
    payload["time_signature"] = "4/7"
    response = client.post("/api/notes-to-alphatex", json=payload)
    assert response.status_code == 422, response.text
    assert response.json()["detail"]["code"] == "invalid_parameter"


def test_notes_to_alphatex_rejects_too_many_notes(monkeypatch) -> None:
    monkeypatch.setattr("app.main._MAX_NOTES_PER_REQUEST", 3)
    response = client.post(
        "/api/notes-to-alphatex",
        json={
            "tempo_bpm": 120,
            "notes": [
                _note_payload(start_s=i * 0.5, end_s=i * 0.5 + 0.5)
                for i in range(4)
            ],
        },
    )
    assert response.status_code == 422
    assert response.json()["detail"]["code"] == "too_many_notes"


def test_notes_to_alphatex_rejects_over_spanning_notes(monkeypatch) -> None:
    monkeypatch.setenv("MAX_AUDIO_DURATION_S", "1")
    response = client.post(
        "/api/notes-to-alphatex",
        json={
            "tempo_bpm": 120,
            "notes": [
                _note_payload(),
                _note_payload(start_s=60.0, end_s=60.5),
            ],
        },
    )
    assert response.status_code == 422
    assert response.json()["detail"]["code"] == "notes_span_too_long"


def test_notes_to_alphatex_rejects_empty_notes() -> None:
    # empty_notes is rejected BEFORE max(end_s)/min(start_s) would run on an
    # empty sequence.
    response = client.post(
        "/api/notes-to-alphatex", json={"tempo_bpm": 120, "notes": []}
    )
    assert response.status_code == 422
    assert response.json()["detail"]["code"] == "empty_notes"


# --- POST /api/notes-to-midi (velocity-preserving export) --------------------


def test_notes_to_midi_preserves_velocities() -> None:
    response = client.post(
        "/api/notes-to-midi",
        json={
            "title": "Velocities",
            "tempo_bpm": 120,
            "instrument": "guitar",
            "notes": [
                _note_payload(pitch=60, velocity=30),
                _note_payload(pitch=64, start_s=0.5, end_s=1.0, velocity=110),
            ],
        },
    )
    assert response.status_code == 200, response.text
    assert response.headers["content-type"].startswith("audio/midi")
    assert "Velocities" in response.headers.get("content-disposition", "")
    # Parse the binary bytes through io.BytesIO (mido needs a binary stream).
    parsed = pretty_midi.PrettyMIDI(BytesIO(response.content))
    notes = sorted(
        (n.pitch, n.velocity) for inst in parsed.instruments for n in inst.notes
    )
    assert notes == [(60, 30), (64, 110)]
    assert parsed.instruments[0].program == 25


def test_notes_to_midi_rejects_empty_notes() -> None:
    response = client.post("/api/notes-to-midi", json={"notes": []})
    assert response.status_code == 422
    assert response.json()["detail"]["code"] == "empty_notes"


def test_notes_to_midi_non_ascii_title_falls_back_to_score_mid() -> None:
    # Non-ASCII titles must never leak raw bytes into the
    # Content-Disposition header: the stem falls back to "score".
    response = client.post(
        "/api/notes-to-midi",
        json={
            "title": "风之诗",
            "tempo_bpm": 120,
            "notes": [_note_payload()],
        },
    )
    assert response.status_code == 200, response.text
    disposition = response.headers.get("content-disposition", "")
    assert disposition == 'attachment; filename="score.mid"'
    assert disposition.isascii()


def test_notes_to_midi_rejects_invalid_request() -> None:
    response = client.post(
        "/api/notes-to-midi",
        json={"tempo_bpm": 500, "notes": [_note_payload()]},
    )
    assert response.status_code == 422
    assert response.json()["detail"]["code"] == "invalid_bpm"
    response = client.post(
        "/api/notes-to-midi",
        json={"instrument": "banjo", "notes": [_note_payload()]},
    )
    assert response.status_code == 422
    assert response.json()["detail"]["code"] == "invalid_instrument"


# --- POST /api/transcribe: additive notes fields (backward compatible) ------


def test_midi_upload_fast_path_returns_notes(tmp_path: Path) -> None:
    spec = [
        (0.0, 60.0 / 90, 60, 100),
        (60.0 / 90, 120.0 / 90, 62, 100),
        (120.0 / 90, 180.0 / 90, 64, 100),
        (180.0 / 90, 240.0 / 90, 65, 100),
    ]
    pm = _make_midi(spec, bpm=90)
    mid = tmp_path / "notes.mid"
    pm.write(str(mid))
    with mid.open("rb") as handle:
        response = client.post(
            "/api/transcribe",
            files={"file": ("notes.mid", handle, "audio/midi")},
        )
    assert response.status_code == 200, response.text
    data = response.json()
    # Original contract fully intact...
    assert data["job_id"]
    assert data["instrument"] == "guitar"
    assert data["time_signature"] == "4/4"
    assert 20 <= data["bpm"] <= 400
    assert re.search(r"\d+\.\d+\.\d+", data["alphatex"])
    assert isinstance(data["warnings"], list)
    # ...plus the additive v3.1 fields.
    assert [n["pitch"] for n in data["notes"]] == [60, 62, 64, 65]
    assert [n["id"] for n in data["notes"]] == ["n0", "n1", "n2", "n3"]
    assert all(1 <= n["velocity"] <= 127 for n in data["notes"])
    assert data["duration_s"] == pytest.approx(240.0 / 90, rel=1e-6)


def test_transcribe_audio_path_response_includes_notes(monkeypatch) -> None:
    # Stubbed audio pipeline: the response must carry the (additive) notes
    # mapped from ConversionResult.
    def fake_transcribe(wav_path, **kwargs):
        return ConversionResult(
            alphatex='\\title "X"\n\\tempo 90\n\\ts 4 4\n.\n3.5.4',
            bpm=90,
            warnings=[],
            notes=[
                TranscribedNote(start_s=0.0, end_s=0.5, pitch=60, velocity=90)
            ],
            duration_s=0.5,
        )

    monkeypatch.setattr("app.main.normalize_to_wav", lambda *a, **k: Path("fake.wav"))
    monkeypatch.setattr("app.main.enforce_duration_limit", lambda *a, **k: 1.0)
    monkeypatch.setattr("app.main.transcribe_wav", fake_transcribe)
    response = client.post(
        "/api/transcribe", files={"file": ("song.wav", b"xx", "audio/wav")}
    )
    assert response.status_code == 200, response.text
    data = response.json()
    assert data["notes"] == [
        {"id": "n0", "pitch": 60, "start_s": 0.0, "end_s": 0.5, "velocity": 90}
    ]
    assert data["duration_s"] == 0.5


def test_stubbed_transcribe_without_notes_defaults_empty(monkeypatch) -> None:
    monkeypatch.setattr("app.main.normalize_to_wav", lambda *a, **k: Path("fake.wav"))
    monkeypatch.setattr("app.main.enforce_duration_limit", lambda *a, **k: 1.0)
    monkeypatch.setattr(
        "app.main.transcribe_wav",
        lambda *a, **k: ConversionResult(
            alphatex='\\title "X"\n\\tempo 90\n\\ts 4 4\n.\n3.5.4',
            bpm=90,
            warnings=[],
        ),
    )
    response = client.post(
        "/api/transcribe", files={"file": ("song.wav", b"xx", "audio/wav")}
    )
    assert response.status_code == 200, response.text
    data = response.json()
    assert data["notes"] == []
    assert data["duration_s"] == 0.0



# --- v3.2: arrangement mode (playable / faithful) on the re-entry path ---------


def test_notes_to_alphatex_rejects_invalid_arrangement() -> None:
    payload = {"tempo_bpm": 120, "notes": [_note_payload()], "arrangement": "jazzy"}
    response = client.post("/api/notes-to-alphatex", json=payload)
    assert response.status_code == 422, response.text
    assert response.json()["detail"]["code"] == "invalid_arrangement"


def test_notes_to_alphatex_arrangement_playable_is_forwarded() -> None:
    # "First Kiss refine" style fixture: a held B2 (47) under a fresh C3
    # (48) -- faithful keeps the m2 tie, playable cuts it. The re-entry
    # endpoint must forward the arrangement verbatim.
    notes = [
        {"pitch": 47, "start_s": 0.0, "end_s": 2.0, "velocity": 100},
        {"pitch": 48, "start_s": 0.5, "end_s": 1.0, "velocity": 100},
    ]
    faithful = client.post(
        "/api/notes-to-alphatex", json={"tempo_bpm": 120, "notes": notes}
    )
    assert faithful.status_code == 200, faithful.text
    playable = client.post(
        "/api/notes-to-alphatex",
        json={"tempo_bpm": 120, "notes": notes, "arrangement": "playable"},
    )
    assert playable.status_code == 200, playable.text
    assert any(
        "Arrangement: cut" in w for w in playable.json()["warnings"]
    ), playable.json()["warnings"]
    assert not any(
        "Arrangement: cut" in w for w in faithful.json()["warnings"]
    )
    assert playable.json()["alphatex"] != faithful.json()["alphatex"]


def test_validated_service_forwards_arrangement() -> None:
    midi = _make_midi([(0.0, 1.0, 47, 100), (0.5, 0.5, 48, 100)], bpm=120)
    result = convert_midi_to_validated_alphatex(
        midi, bpm=120, overtone_filter_enabled=False,
        drop_high_out_of_range=False, skip_cleanup=True, arrangement="playable",
    )
    assert any("Arrangement: cut" in w for w in result.warnings)
    # None (the default) keeps the faithful behavior.
    historic = convert_midi_to_validated_alphatex(
        midi, bpm=120, overtone_filter_enabled=False,
        drop_high_out_of_range=False, skip_cleanup=True,
    )
    assert not any("Arrangement: cut" in w for w in historic.warnings)


def test_notes_to_alphatex_playable_composes_with_skip_cleanup() -> None:
    # skip_cleanup=True + arrangement="playable" compose cleanly: the
    # playable logic runs entirely AFTER the cleanup stage (on the
    # quantized events), so the edited notes are still the source of
    # truth -- no Stage 2-7 denoising is re-run, and a hand-added quiet
    # note survives verbatim.
    midi = _make_midi([(0.0, 0.5, 60, 100), (0.6, 0.62, 67, 1)], bpm=120)
    result = convert_midi_to_validated_alphatex(
        midi,
        bpm=120,
        overtone_filter_enabled=False,
        drop_high_out_of_range=False,
        skip_cleanup=True,
        arrangement="playable",
    )
    assert [n.pitch for n in result.notes] == [60, 67]  # no re-filtering
    assert "3.1" in result.alphatex  # the quiet G4 survives verbatim
    assert validate_alphatex(result.alphatex).valid

