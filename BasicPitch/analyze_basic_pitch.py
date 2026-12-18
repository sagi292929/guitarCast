#!/usr/bin/env python

"""Transcribe overlapping notes from an audio file using Basic Pitch."""

import argparse
from dataclasses import dataclass
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent.parent
PITCH_NAMES = ("C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B")


@dataclass
class DetectedNote:
    start: float
    end: float
    note: str
    octave_number: int


def analyze_audio(input_path):
    from basic_pitch.inference import predict

    _, _, note_events = predict(str(input_path))
    notes = [
        DetectedNote(
            start=round(float(start), 3),
            end=round(float(end), 3),
            note=PITCH_NAMES[pitch % 12],
            octave_number=pitch // 12 - 1,
        )
        for start, end, pitch, _, _ in note_events
    ]
    return sorted(notes, key=lambda detected: (detected.start, detected.octave_number, detected.note))


def main():
    parser = argparse.ArgumentParser(
        description="Transcribe overlapping notes using Basic Pitch."
    )
    parser.add_argument(
        "input_file",
        nargs="?",
        type=Path,
        default=PROJECT_ROOT / "Audio3.wav",
        help="audio file to analyze (default: Audio3.wav in the project root)",
    )
    input_path = parser.parse_args().input_file.resolve()
    if not input_path.is_file():
        parser.error(f"input file does not exist: {input_path}")

    notes = analyze_audio(input_path)
    print(f"Input: {input_path}")
    print(f"Detected notes: {len(notes)}")
    print(notes)


if __name__ == "__main__":
    main()
