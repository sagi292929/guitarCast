"""Shared representation of a detected audio event."""

from dataclasses import dataclass
from typing import Optional


@dataclass
class DetectedAudioEvent:
    start: float
    end: float
    note: str
    octave_number: int
    amplitude: Optional[float] = None
    rms_amplitude: Optional[float] = None
    peak_amplitude: Optional[float] = None
    spectrogram: Optional[list[float]] = None
    mel_spectrogram: Optional[list[float]] = None
    spectral_centroid_hz: Optional[float] = None
    mfcc: Optional[list[float]] = None
