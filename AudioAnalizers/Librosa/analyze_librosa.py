#!/usr/bin/env python

"""Detect note onsets and estimate pitches in an audio file with librosa."""

import argparse
from pathlib import Path
import sys

import librosa
import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[2]
if __package__ in (None, ""):
    sys.path.insert(0, str(PROJECT_ROOT))

from Generics.detected_audio_event import DetectedAudioEvent
from config import default_audio_path
from Reporter.reporter import report_notes


SAMPLE_RATE = 22050
HOP_LENGTH = 512
ATTACK_SKIP_SECONDS = 0.08
MIN_AUDIBLE_SECONDS = 0.12


def analyze_audio(input_path, min_rms_db=-22.0):
    y, sr = librosa.load(str(input_path), sr=SAMPLE_RATE, mono=True)
    if y.size == 0:
        raise ValueError(f"No audio samples were loaded from {input_path}")

    onset_frames = librosa.onset.onset_detect(
        y=y, sr=sr, hop_length=HOP_LENGTH, backtrack=True
    )
    onset_times = librosa.frames_to_time(onset_frames, sr=sr, hop_length=HOP_LENGTH)

    f0 = librosa.yin(
        y,
        fmin=librosa.note_to_hz("E2") * 0.9,
        fmax=librosa.note_to_hz("E6"),
        sr=sr,
        hop_length=HOP_LENGTH,
    )
    times = librosa.times_like(f0, sr=sr, hop_length=HOP_LENGTH)
    rms = librosa.feature.rms(y=y, hop_length=HOP_LENGTH)[0]
    rms_threshold = float(np.max(rms)) * 10 ** (min_rms_db / 20)
    min_frames = int(np.ceil(MIN_AUDIBLE_SECONDS * sr / HOP_LENGTH))

    notes: list[DetectedAudioEvent] = []
    for i, start in enumerate(onset_times):
        end = onset_times[i + 1] if i + 1 < len(onset_times) else len(y) / sr
        mask = (
            (times >= start + ATTACK_SKIP_SECONDS)
            & (times < end)
            & (rms > rms_threshold)
        )
        segment = f0[mask]
        segment = segment[np.isfinite(segment) & (segment > 0)]
        if segment.size >= min_frames:
            midi = int(np.round(librosa.hz_to_midi(np.median(segment))))
            notes.append(
                DetectedAudioEvent(
                    start=round(float(start), 3),
                    end=round(float(end), 3),
                    note=librosa.midi_to_note(midi, octave=False),
                    octave_number=(midi // 12) - 1,
                )
            )

    return notes


def main():
    parser = argparse.ArgumentParser(
        description="Detect note onsets and estimate pitches with librosa."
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
        default=-22.0,
        help="minimum frame RMS in dB relative to the recording's loudest frame (default: -22)",
    )
    parser.add_argument("--report-run-id", help=argparse.SUPPRESS)
    args = parser.parse_args()
    input_path = (args.input_file if args.input_file is not None else default_audio_path()).resolve()

    if not input_path.is_file():
        parser.error(f"input file does not exist: {input_path}")
    if not np.isfinite(args.min_rms_db) or args.min_rms_db > 0:
        parser.error("--min-rms-db must be a finite number no greater than 0")

    notes = analyze_audio(input_path, min_rms_db=args.min_rms_db)
    report_notes("Librosa", notes, input_path, run_id=args.report_run_id)


if __name__ == "__main__":
    main()
