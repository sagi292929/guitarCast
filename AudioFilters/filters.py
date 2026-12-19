"""Filters for Basic Pitch note events."""

from Generics.detected_audio_event import DetectedAudioEvent


def filter_amplitude(notes: list[DetectedAudioEvent]) -> list[DetectedAudioEvent]:
    """Keep notes with a model amplitude strictly greater than 0.55."""
    return [note for note in notes if note.amplitude is not None and note.amplitude > 0.55]