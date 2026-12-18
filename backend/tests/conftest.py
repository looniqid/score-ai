"""Shared helpers for the Score-AI backend test suite."""

from __future__ import annotations

import math
import struct
import wave
from pathlib import Path
from typing import Sequence

import pytest


def write_wav(
    path: Path,
    *,
    duration_s: float,
    sample_rate: int = 22050,
    channels: int = 1,
    frequencies: Sequence[float] = (440.0,),
    amplitude: float = 0.6,
) -> Path:
    """Write a synthetic sine-wave PCM WAV file (mix of ``frequencies``)."""
    n_frames = max(1, int(duration_s * sample_rate))
    frames = bytearray()
    for i in range(n_frames):
        if frequencies:
            value = sum(math.sin(2.0 * math.pi * f * i / sample_rate) for f in frequencies)
            value = amplitude * value / len(frequencies)
        else:
            value = 0.0
        sample = int(max(-1.0, min(1.0, value)) * 32767)
        for _ in range(channels):
            frames += struct.pack("<h", sample)
    with wave.open(str(path), "wb") as wav:
        wav.setnchannels(channels)
        wav.setsampwidth(2)
        wav.setframerate(sample_rate)
        wav.writeframes(bytes(frames))
    return path


@pytest.fixture
def sine_wav(tmp_path: Path) -> Path:
    """A 2-second mono 22050 Hz WAV containing an A4 (440 Hz) sine wave."""
    return write_wav(tmp_path / "sine_440.wav", duration_s=2.0)


def write_melody_wav(
    path: Path,
    notes: Sequence[tuple[float, float]],
    *,
    sample_rate: int = 22050,
    amplitude: float = 0.6,
) -> Path:
    """Write a stepped melody WAV; each note is ``(duration_s, fundamental_hz)``.

    Every note gets a 2nd harmonic and a short attack/release envelope so
    basic-pitch onset detection triggers reliably (a plain constant sine
    gives weak onsets).
    """
    frames = bytearray()
    for duration_s, fundamental in notes:
        n_frames = max(1, int(duration_s * sample_rate))
        attack = max(1, int(0.02 * sample_rate))
        release = max(1, int(0.05 * sample_rate))
        for i in range(n_frames):
            t = i / sample_rate
            envelope = min(1.0, i / attack, (n_frames - i) / release)
            value = amplitude * envelope * (
                0.6 * math.sin(2.0 * math.pi * fundamental * t)
                + 0.25 * math.sin(2.0 * math.pi * 2.0 * fundamental * t)
            )
            sample = int(max(-1.0, min(1.0, value)) * 32767)
            frames += struct.pack("<h", sample)
    with wave.open(str(path), "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(sample_rate)
        wav.writeframes(bytes(frames))
    return path


@pytest.fixture
def melody_wav(tmp_path: Path) -> Path:
    """A 2-second C-major arpeggio (C4 E4 G4 C5), half a second per note."""
    return write_melody_wav(
        tmp_path / "melody.wav",
        [(0.5, 261.63), (0.5, 329.63), (0.5, 392.0), (0.5, 523.25)],
    )