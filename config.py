"""Project-wide audio input configuration."""

from pathlib import Path


audio_file_name = "Audio4"


def default_audio_path() -> Path:
    """Return the configured WAV file in the AudioFiles directory."""
    return Path(__file__).resolve().parent / "AudioFiles" / f"{audio_file_name}.wav"
