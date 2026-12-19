#!/usr/bin/env python

"""Estimate overlapping notes using Essentia's MultiPitchMelodia."""

import argparse
import math
from pathlib import Path
import sys

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[2]
if __package__ in (None, ""):
    sys.path.insert(0, str(PROJECT_ROOT))

from Generics.detected_audio_event import DetectedAudioEvent
from config import default_audio_path
from Reporter.reporter import report_notes


SAMPLE_RATE = 44100
FRAME_SIZE = 2048
HOP_SIZE = 256
PITCH_NAMES = ("C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B")


def pitches_to_notes(pitch_frames, duration, min_duration=0.1, max_gap=0.05, hop_size=HOP_SIZE):
    """Group consecutive frame estimates of the same MIDI pitch into notes."""
    hop_seconds = hop_size / SAMPLE_RATE
    active = {}
    notes = []

    def finish(midi):
        start, last = active.pop(midi)
        end = min(duration, (last + 1) * hop_seconds)
        start_time = start * hop_seconds
        if end - start_time >= min_duration:
            notes.append(
                DetectedAudioEvent(
                    start=round(start_time, 3),
                    end=round(end, 3),
                    note=PITCH_NAMES[midi % 12],
                    octave_number=midi // 12 - 1,
                )
            )

    for frame_index, frequencies in enumerate(pitch_frames):
        current = {
            int(round(69 + 12 * math.log2(float(hz) / 440)))
            for hz in frequencies
            if math.isfinite(hz) and hz > 0
        }
        for midi, (_, last) in list(active.items()):
            if (frame_index - last - 1) * hop_seconds > max_gap:
                finish(midi)
        for midi in current:
            if midi in active:
                active[midi] = (active[midi][0], frame_index)
            else:
                active[midi] = (frame_index, frame_index)

    for midi in list(active):
        finish(midi)
    return sorted(notes, key=lambda note: (note.start, note.octave_number, note.note))


def audible_frames(audio, hop_size, min_rms_db):
    padded = np.pad(audio, (FRAME_SIZE // 2, FRAME_SIZE // 2))
    frame_count = (len(audio) + hop_size - 1) // hop_size
    rms = np.array(
        [
            np.sqrt(np.mean(padded[i * hop_size : i * hop_size + FRAME_SIZE] ** 2))
            for i in range(frame_count)
        ]
    )
    threshold = float(np.max(rms)) * 10 ** (min_rms_db / 20)
    return rms > threshold


def analyze_audio(input_path, min_rms_db=-35.0):
    import essentia.standard as es

    audio = es.MonoLoader(filename=str(input_path), sampleRate=SAMPLE_RATE)()
    if not len(audio):
        raise ValueError(f"No audio samples were loaded from {input_path}")

    duration = len(audio) / SAMPLE_RATE
    audible = audible_frames(audio, HOP_SIZE, min_rms_db)
    frame_count = len(audible)
    algorithm = es.MultiPitchMelodia(
        sampleRate=SAMPLE_RATE,
        frameSize=FRAME_SIZE,
        hopSize=HOP_SIZE,
        minFrequency=70,
        maxFrequency=1400,
        minDuration=100,
        timeContinuity=50,
        filterIterations=3,
        harmonicWeight=0.8,
    )
    estimates = algorithm(audio)
    if len(estimates) < frame_count:
        raise RuntimeError("Essentia returned fewer Melodia frames than expected")
    pitch_frames = [
        estimates[i] if audible[i] else ()
        for i in range(frame_count)
    ]

    return pitches_to_notes(pitch_frames, duration)


def main():
    parser = argparse.ArgumentParser(
        description="Estimate overlapping guitar notes with Essentia multipitch."
    )
    parser.add_argument(
        "input_file",
        nargs="?",
        type=Path,
        help="audio file to analyze (default: configured WAV in AudioFiles)",
    )
    parser.add_argument(
        "--min-rms-db",
        type=float,
        default=-35.0,
        help="minimum frame RMS in dB relative to the loudest frame (default: -35)",
    )
    parser.add_argument("--report-run-id", help=argparse.SUPPRESS)
    args = parser.parse_args()
    input_path = (args.input_file if args.input_file is not None else default_audio_path()).resolve()
    if not input_path.is_file():
        parser.error(f"input file does not exist: {input_path}")
    if not math.isfinite(args.min_rms_db) or args.min_rms_db > 0:
        parser.error("--min-rms-db must be a finite number no greater than 0")

    try:
        import essentia.standard  # noqa: F401
    except ModuleNotFoundError as error:
        if error.name not in ("essentia", "essentia.standard"):
            raise
        parser.exit(
            1,
            "Essentia is not installed in this Python environment. "
            "See AudioAnalizers/Essentia/README.md for Linux/WSL setup.\n",
        )

    notes = analyze_audio(input_path, min_rms_db=args.min_rms_db)
    report_notes("Essentia multipitch melodia", notes, input_path, run_id=args.report_run_id)


if __name__ == "__main__":
    main()
