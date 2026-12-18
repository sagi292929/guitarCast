"""Shared representation of an estimated musical note."""

from dataclasses import dataclass
from typing import Optional


@dataclass
class DetectedNote:
    start: float
    end: float
    note: str
    octave_number: int
    amplitude: Optional[float] = None
