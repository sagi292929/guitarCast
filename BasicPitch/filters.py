"""Filters for Basic Pitch note events."""

from Generics.detected_note import DetectedNote


def filter_amplitude(notes: list[DetectedNote]) -> list[DetectedNote]:
    """Keep notes with a model amplitude strictly greater than 0.55."""
    return [note for note in notes if note.amplitude is not None and note.amplitude > 0.55]