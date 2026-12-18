"""Service layer for the Score-AI backend.

Step 2 modules:
* ``alphatex_validator``: deterministic alphaTex gate (no LLM involved).
* ``midi_to_alphatex``: MIDI quantization + guitar TAB mapping + alphaTex export.

Step 3 modules:
* ``audio_fetcher``: uploads / yt-dlp downloads + ffmpeg WAV normalization.
* ``transcriber``: basic-pitch (ONNX, TensorFlow-free) audio transcription.
"""
