"""Pluggable audio transcription backends for Score-AI (v2 Step 2).

A transcription backend turns a normalized mono 22050 Hz WAV into a
``pretty_midi.PrettyMIDI`` object that feeds the shared converter +
validator stage. Backends register themselves in a module-level registry;
``app.main`` and ``app.services.transcriber`` look backends up by id and
never hardcode a specific engine.

Future-backend contract (not implemented yet -- intentionally)
---------------------------------------------------------------
A local CLI command or remote GPU endpoint that produces a ``.mid`` file
plugs into this exact registry without touching ``main.py`` or
``midi_to_alphatex.py`` by implementing the same two methods::

    class RemoteGpuBackend(TranscriptionBackend):
        id = "remote_gpu"
        label = "Remote GPU service"
        description = "..."

        def availability(self) -> tuple[bool, str | None]:
            # e.g. ping the endpoint / check the CLI binary exists
            ...

        def transcribe_to_midi(
            self, wav_path, *, params: TranscriptionPresetParams
        ) -> pretty_midi.PrettyMIDI:
            downloaded_mid = ...  # fetch/produce the .mid file
            return pretty_midi.PrettyMIDI(str(downloaded_mid))  # one line

    register_backend(RemoteGpuBackend())

The interface deliberately returns the in-memory ``PrettyMIDI`` (instead of
a ``Path``) so the default basic-pitch path stays behaviorally identical:
no intermediate ``.mid`` write + re-parse, and no temp-workspace plumbing
through the interface. External backends simply parse their file into a
``PrettyMIDI`` inside their own implementation.

Sensitivity presets are a registry-level concept (currently consumed only
by the basic-pitch backend). ``balanced`` resolves every parameter to
``None`` -- meaning "use the ``BASIC_PITCH_*`` environment defaults" -- so
the default request behavior is unchanged and env overrides keep winning.
A future backend is free to ignore or reinterpret preset parameters.
"""

from __future__ import annotations

import importlib.util
from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import ClassVar, Optional

import pretty_midi

from app.config import (
    get_basic_pitch_frame_threshold,
    get_basic_pitch_min_note_length_ms,
    get_basic_pitch_onset_threshold,
)


@dataclass(frozen=True)
class TranscriptionPresetParams:
    """Resolved inference sensitivity knobs (``None`` = env/server default)."""

    onset_threshold: Optional[float] = None
    frame_threshold: Optional[float] = None
    minimum_note_length_ms: Optional[float] = None


@dataclass(frozen=True)
class PresetSpec:
    """A named sensitivity preset exposed through /api/transcribe-options."""

    id: str
    label: str
    description: str
    params: TranscriptionPresetParams


PRESETS: dict[str, PresetSpec] = {
    "balanced": PresetSpec(
        id="balanced",
        label="Balanced",
        description=(
            "Server/env defaults (basic-pitch: onset 0.5, frame 0.3, "
            "minimum note length 127.7 ms by default)."
        ),
        params=TranscriptionPresetParams(),
    ),
    "clean": PresetSpec(
        id="clean",
        label="Clean",
        description=(
            "Stricter onset/frame thresholds and a longer minimum note "
            "length; fewer noisy ghost notes."
        ),
        params=TranscriptionPresetParams(
            onset_threshold=0.65,
            frame_threshold=0.45,
            minimum_note_length_ms=160.0,
        ),
    ),
    "sensitive": PresetSpec(
        id="sensitive",
        label="Sensitive",
        description=(
            "Looser thresholds and a shorter minimum note length; catches "
            "softer fingerstyle notes (may surface more overtones, which "
            "the overtone filter then cleans)."
        ),
        params=TranscriptionPresetParams(
            onset_threshold=0.35,
            frame_threshold=0.2,
            minimum_note_length_ms=90.0,
        ),
    ),
}


def get_preset(preset_id: str) -> PresetSpec:
    """Look up a sensitivity preset by id (raises ``ValueError`` if unknown)."""
    try:
        return PRESETS[preset_id]
    except KeyError:
        available = ", ".join(sorted(PRESETS)) or "none"
        raise ValueError(
            f"unknown transcription preset {preset_id!r} (available: {available})"
        ) from None


def list_presets() -> list[PresetSpec]:
    """All registered sensitivity presets, in registry order."""
    return list(PRESETS.values())


class TranscriptionBackend(ABC):
    """A WAV -> PrettyMIDI transcription engine behind the registry."""

    id: ClassVar[str]
    label: ClassVar[str]
    description: ClassVar[str]

    @abstractmethod
    def availability(self) -> tuple[bool, Optional[str]]:
        """Return ``(available, unavailable_reason)``; reason is ``None`` when available.

        The check must be cheap and side-effect free: it runs on every
        ``GET /api/transcribe-options`` request.
        """

    @abstractmethod
    def transcribe_to_midi(
        self, wav_path: Path | str, *, params: TranscriptionPresetParams
    ) -> pretty_midi.PrettyMIDI:
        """Transcribe the normalized WAV into a ``PrettyMIDI`` object.

        Raises whatever the underlying engine raises; the caller
        (:func:`app.services.transcriber.transcribe_wav`) wraps unexpected
        exceptions into ``TranscriptionError``.
        """


class BasicPitchOnnxBackend(TranscriptionBackend):
    """The default engine: basic-pitch ICASSP 2022 model on ONNX Runtime (CPU).

    TensorFlow is never imported (all TF paths in basic-pitch are guarded);
    the ONNX model ships inside the wheel. The ``predict()`` sensitivity
    parameters are post-processing on the model's output frames, so the
    single cached ONNX session is shared across all presets and requests
    with zero reload cost.
    """

    id = "basic_pitch"
    label = "basic-pitch (ONNX, CPU)"
    description = "ICASSP 2022 basic-pitch model on the ONNX runtime (CPU)."

    def availability(self) -> tuple[bool, Optional[str]]:
        # find_spec is instant and does not import the package (importing
        # basic_pitch emits coremltools/tflite/tensorflow warnings). Broken
        # distribution metadata (ImportError/ValueError) or a stubbed
        # module must report (False, reason) instead of raising so
        # GET /api/transcribe-options can never 500 on this check. A
        # broken-but-present install still surfaces as a 500
        # transcription_failed at use time.
        try:
            found = importlib.util.find_spec("basic_pitch") is not None
        except (ImportError, ValueError) as exc:
            return False, f"basic-pitch availability check failed: {exc}"
        if found:
            return True, None
        return False, "basic-pitch is not installed in this environment."

    def transcribe_to_midi(
        self, wav_path: Path | str, *, params: TranscriptionPresetParams
    ) -> pretty_midi.PrettyMIDI:
        # Lazy, call-time imports: (1) avoids the module-level import cycle
        # with app.services.transcriber, and (2) keeps the existing test
        # monkeypatch seams (app.services.transcriber._get_model and
        # basic_pitch.inference.predict) intercepting exactly as before.
        from app.services.transcriber import _get_model
        from basic_pitch.inference import predict

        model = _get_model()
        _model_output, midi_data, _note_events = predict(
            audio_path=str(wav_path),
            model_or_model_path=model,
            onset_threshold=(
                params.onset_threshold
                if params.onset_threshold is not None
                else get_basic_pitch_onset_threshold()
            ),
            frame_threshold=(
                params.frame_threshold
                if params.frame_threshold is not None
                else get_basic_pitch_frame_threshold()
            ),
            minimum_note_length=(
                params.minimum_note_length_ms
                if params.minimum_note_length_ms is not None
                else get_basic_pitch_min_note_length_ms()
            ),
        )
        return midi_data


_BACKENDS: dict[str, TranscriptionBackend] = {}


def register_backend(backend: TranscriptionBackend) -> None:
    """Register (or replace) a backend in the global registry."""
    _BACKENDS[backend.id] = backend


def get_backend(backend_id: str) -> TranscriptionBackend:
    """Look up a backend by id (raises ``ValueError`` if unknown)."""
    try:
        return _BACKENDS[backend_id]
    except KeyError:
        available = ", ".join(sorted(_BACKENDS)) or "none"
        raise ValueError(
            f"unknown transcription backend {backend_id!r} (available: {available})"
        ) from None


def list_backends() -> list[TranscriptionBackend]:
    """All registered backends, in registration order."""
    return list(_BACKENDS.values())


register_backend(BasicPitchOnnxBackend())