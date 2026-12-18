#!/usr/bin/env python

"""Transcribe overlapping notes from an audio file using Basic Pitch."""

import argparse
from pathlib import Path
import sys


PROJECT_ROOT = Path(__file__).resolve().parent.parent
if __package__ in (None, ""):
    sys.path.insert(0, str(PROJECT_ROOT))

from Generics.detected_note import DetectedNote
from BasicPitch.filters import filter_amplitude
from config import default_audio_path


PITCH_NAMES = ("C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B")


def analyze_audio(input_path):
    from basic_pitch.inference import predict

    _, _, note_events = predict(str(input_path))
    notes = [
        DetectedNote(
            start=round(float(start), 3),
            end=round(float(end), 3),
            note=PITCH_NAMES[pitch % 12],
            octave_number=pitch // 12 - 1,
            amplitude=float(amplitude),
        )
        for start, end, pitch, amplitude, _ in note_events
    ]
    notes = filter_amplitude(notes)
    return sorted(notes, key=lambda detected: (detected.start, detected.octave_number, detected.note))


def main():
    parser = argparse.ArgumentParser(
        description="Transcribe overlapping notes using Basic Pitch."
    )
    parser.add_argument(
        "input_file",
        nargs="?",
        type=Path,
        help="audio file to analyze (default: configured WAV in AudioFiles)",
    )
    args = parser.parse_args()
    input_path = (args.input_file if args.input_file is not None else default_audio_path()).resolve()
    if not input_path.is_file():
        parser.error(f"input file does not exist: {input_path}")

    notes = analyze_audio(input_path)
    print(f"Input: {input_path}")
    print(f"Detected notes: {len(notes)}")
    print(notes)


if __name__ == "__main__":
    main()
