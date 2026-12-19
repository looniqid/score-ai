"""Tests for the pluggable transcription backend registry (v2 Step 2).

Covers registry lookup, availability reporting, and sensitivity preset
resolution. Request-level forwarding/422 behavior is covered in
``test_transcriber.py`` and ``test_transcribe_api.py``.
"""

import pytest

from app.services.transcription_backends import (
    PRESETS,
    BasicPitchOnnxBackend,
    TranscriptionPresetParams,
    get_backend,
    get_preset,
    list_backends,
    list_presets,
    register_backend,
)


def test_registry_contains_basic_pitch_default_backend() -> None:
    backend = get_backend("basic_pitch")
    assert isinstance(backend, BasicPitchOnnxBackend)
    assert backend.id == "basic_pitch"
    assert backend.label
    assert backend.description


def test_get_backend_unknown_id_raises_value_error() -> None:
    try:
        get_backend("neural_db")
    except ValueError as exc:
        assert "neural_db" in str(exc)
        assert "basic_pitch" in str(exc)
    else:
        raise AssertionError("expected ValueError for unknown backend id")


def test_list_backends_reports_basic_pitch_available() -> None:
    backends = list_backends()
    assert [b.id for b in backends] == ["basic_pitch"]
    available, reason = backends[0].availability()
    assert available is True
    assert reason is None


def test_balanced_preset_resolves_to_env_defaults() -> None:
    spec = get_preset("balanced")
    # All None => "use the BASIC_PITCH_* env defaults" (behavior identical
    # to a request that sends no preset at all).
    assert spec.params == TranscriptionPresetParams()


def test_clean_and_sensitive_presets_have_absolute_values() -> None:
    clean = get_preset("clean").params
    assert clean.onset_threshold == 0.65
    assert clean.frame_threshold == 0.45
    assert clean.minimum_note_length_ms == 160.0
    sensitive = get_preset("sensitive").params
    assert sensitive.onset_threshold == 0.35
    assert sensitive.frame_threshold == 0.2
    assert sensitive.minimum_note_length_ms == 90.0
    # Strictly bracketing the basic-pitch library defaults (0.5 / 0.3).
    assert clean.onset_threshold > 0.5 > sensitive.onset_threshold
    assert clean.frame_threshold > 0.3 > sensitive.frame_threshold


def test_get_preset_unknown_id_raises_value_error() -> None:
    try:
        get_preset("turbo")
    except ValueError as exc:
        assert "turbo" in str(exc)
        assert "balanced" in str(exc)
    else:
        raise AssertionError("expected ValueError for unknown preset id")


def test_list_presets_returns_all_three_in_order() -> None:
    assert [p.id for p in list_presets()] == ["balanced", "clean", "sensitive"]
    assert set(PRESETS) == {p.id for p in list_presets()}


def test_register_backend_replaces_by_id() -> None:
    class FakeBackend(BasicPitchOnnxBackend):
        def transcribe_to_midi(self, wav_path, *, params):  # pragma: no cover
            raise AssertionError("never called")

    register_backend(FakeBackend())
    try:
        assert isinstance(get_backend("basic_pitch"), FakeBackend)
    finally:
        register_backend(BasicPitchOnnxBackend())
    assert isinstance(get_backend("basic_pitch"), BasicPitchOnnxBackend)