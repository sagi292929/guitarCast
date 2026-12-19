#!/usr/bin/env python

"""Analyze tempo and key with Essentia, with optional JSON metadata export."""

import argparse
import math
from pathlib import Path
import sys

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if __package__ in (None, ""):
    sys.path.insert(0, str(PROJECT_ROOT))

from config import default_audio_path
from Reporter.reporter import report_analysis


SAMPLE_RATE = 44100
TUNING_FRAME_SIZE = 8192
TUNING_HOP_SIZE = 4096


def estimate_tuning(audio, es):
    """Estimate tuning from tonal spectral peaks, or use A440 if none exist."""
    spectrum = es.Spectrum(size=TUNING_FRAME_SIZE)
    window = es.Windowing(type="hann", size=TUNING_FRAME_SIZE)
    peaks = es.SpectralPeaks(
        sampleRate=SAMPLE_RATE, minFrequency=70, maxFrequency=1400,
        maxPeaks=30, orderBy="magnitude",
    )
    frequencies = []
    magnitudes = []
    for frame in es.FrameGenerator(
        audio, frameSize=TUNING_FRAME_SIZE, hopSize=TUNING_HOP_SIZE, startFromZero=True
    ):
        magnitude = spectrum(window(frame))
        power = np.square(magnitude)
        total_power = float(np.sum(power))
        if total_power <= 1e-12 or float(np.max(power)) / total_power < 0.05:
            continue
        frame_frequencies, frame_magnitudes = peaks(magnitude)
        if len(frame_magnitudes):
            keep = frame_magnitudes >= frame_magnitudes[0] * 0.1
            frequencies.extend(frame_frequencies[keep])
            magnitudes.extend(frame_magnitudes[keep])
    if not frequencies:
        return 440.0, "fallback"
    tuning, _ = es.TuningFrequency()(
        np.asarray(frequencies, dtype=np.float32), np.asarray(magnitudes, dtype=np.float32)
    )
    if not math.isfinite(tuning) or tuning <= 0:
        raise ValueError(f"Essentia returned an invalid tuning frequency: {tuning}")
    return float(tuning), "estimated"


def analyze_audio(input_path, output_path=None, run_id=None):
    import essentia.standard as es

    audio = es.MonoLoader(filename=str(input_path), sampleRate=SAMPLE_RATE)()
    if len(audio) == 0:
        raise ValueError(f"No audio samples were loaded from {input_path}")

    bpm, beats, confidence, _, _ = es.RhythmExtractor2013(method="multifeature")(
        audio
    )
    tuning_frequency, tuning_source = estimate_tuning(audio, es)
    key, scale, strength = es.KeyExtractor(
        sampleRate=SAMPLE_RATE, tuningFrequency=tuning_frequency
    )(audio)

    data = {
        "bpm": float(bpm),
        "bpm_confidence": float(confidence),
        "detected_beats": len(beats),
        "key": str(key),
        "scale": str(scale),
        "key_strength": float(strength),
        "tuning_frequency_hz": tuning_frequency,
        "tuning_source": tuning_source,
    }

    if output_path is not None:
        features, _ = es.MusicExtractor(
            lowlevelStats=["mean", "stdev"],
            rhythmStats=["mean", "stdev"],
            tonalStats=["mean", "stdev"],
        )(str(input_path))
        data["music_extractor_bpm"] = float(features["rhythm.bpm"])
        data["danceability"] = float(features["rhythm.danceability"])
        data["music_extractor_key"] = str(features["tonal.key_edma.key"])
        data["music_extractor_scale"] = str(features["tonal.key_edma.scale"])
        data["integrated_loudness_lufs"] = float(
            features["lowlevel.loudness_ebu128.integrated"]
        )
        data["metadata_file"] = str(output_path)
        es.YamlOutput(filename=str(output_path), format="json")(features)
    report_analysis("Essentia tempo and key", input_path, data, run_id=run_id)


def main():
    parser = argparse.ArgumentParser(
        description="Estimate tempo and key with Essentia, optionally exporting metadata."
    )
    parser.add_argument(
        "input_file",
        nargs="?",
        type=Path,
        help="audio file to analyze (default: configured WAV in AudioFiles)",
    )
    parser.add_argument(
        "--json",
        type=Path,
        metavar="OUTPUT_FILE",
        help="also run MusicExtractor and save its aggregate features as JSON",
    )
    parser.add_argument("--report-run-id", help=argparse.SUPPRESS)
    args = parser.parse_args()
    input_path = (args.input_file if args.input_file is not None else default_audio_path()).resolve()
    output_path = args.json.resolve() if args.json is not None else None
    if not input_path.is_file():
        parser.error(f"input file does not exist: {input_path}")
    if output_path is not None:
        if output_path == input_path:
            parser.error("JSON output must be different from the input file")
        if output_path.exists():
            parser.error(f"JSON output already exists: {output_path}")
        if not output_path.parent.is_dir():
            parser.error(f"JSON output directory does not exist: {output_path.parent}")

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
    analyze_audio(input_path, output_path, run_id=args.report_run_id)


if __name__ == "__main__":
    main()
