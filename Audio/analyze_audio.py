#!/usr/bin/env python

"""Analyze an audio file and save an A-weighted version using aubio."""

import argparse
from pathlib import Path
import sys

import aubio


HOP_SIZE = 256
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if __package__ in (None, ""):
    sys.path.insert(0, str(PROJECT_ROOT))

from config import default_audio_path


def analyze_audio(input_path, output_path):
    source = aubio.source(str(input_path), 0, HOP_SIZE)
    samplerate = source.samplerate

    audio_filter = aubio.digital_filter(7)
    audio_filter.set_a_weighting(samplerate)
    sink = aubio.sink(str(output_path), samplerate)

    total_frames = 0
    input_peak = 0.0
    filtered_peak = 0.0
    input_sum_squares = 0.0
    filtered_sum_squares = 0.0

    while True:
        samples, read = source()
        filtered_samples = audio_filter(samples)
        sink(filtered_samples, read)

        if read:
            input_peak = max(input_peak, float(abs(samples).max()))
            filtered_peak = max(filtered_peak, float(abs(filtered_samples).max()))
            input_sum_squares += float(samples[:read].dot(samples[:read]))
            filtered_sum_squares += float(
                filtered_samples[:read].dot(filtered_samples[:read])
            )
            total_frames += read

        if read < source.hop_size:
            break

    if total_frames == 0:
        raise ValueError(f"No audio frames were read from {input_path}")

    duration = total_frames / float(samplerate)
    input_rms = (input_sum_squares / total_frames) ** 0.5
    filtered_rms = (filtered_sum_squares / total_frames) ** 0.5

    print(f"Input: {source.uri}")
    print(f"Frames: {total_frames}")
    print(f"Sample rate: {samplerate} Hz")
    print(f"Duration: {duration:.2f} seconds")
    print(f"Input peak amplitude: {input_peak:.6f}")
    print(f"Input RMS amplitude: {input_rms:.6f}")
    print(f"A-weighted peak amplitude: {filtered_peak:.6f}")
    print(f"A-weighted RMS amplitude: {filtered_rms:.6f}")
    print(f"Filtered output: {sink.uri}")


def main():
    parser = argparse.ArgumentParser(
        description="Analyze an audio file and save an A-weighted WAV."
    )
    parser.add_argument(
        "input_file",
        nargs="?",
        type=Path,
        help="audio file to analyze (default: configured WAV in AudioFiles)",
    )
    parser.add_argument(
        "output_file",
        nargs="?",
        type=Path,
        help="filtered output file (default: Audio/filtered_<input name>.wav)",
    )
    args = parser.parse_args()

    input_path = (args.input_file if args.input_file is not None else default_audio_path()).resolve()
    if not input_path.is_file():
        parser.error(f"input file does not exist: {input_path}")

    output_path = args.output_file
    if output_path is None:
        output_path = Path(__file__).resolve().parent / f"filtered_{input_path.stem}.wav"
    output_path = output_path.resolve()

    if output_path == input_path:
        parser.error("output file must be different from the input file")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    analyze_audio(input_path, output_path)


if __name__ == "__main__":
    main()
