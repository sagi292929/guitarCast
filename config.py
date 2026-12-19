"""Project-wide audio input configuration."""

from pathlib import Path


default_audio_file_name = "Audio3"

isFilterd = False

def default_audio_path() -> Path:
    """Return the configured WAV file in the AudioFiles directory."""
    return Path(__file__).resolve().parent / "AudioFiles" / f"{default_audio_file_name}.wav"
