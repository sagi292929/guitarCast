#!/usr/bin/env python

"""Analyze tempo and key with Essentia, with optional JSON metadata export."""

import argparse
from pathlib import Path
import sys


PROJECT_ROOT = Path(__file__).resolve().parent.parent
if __package__ in (None, ""):
    sys.path.insert(0, str(PROJECT_ROOT))

from config import default_audio_path


def analyze_audio(input_path, output_path=None):
    import essentia.standard as es

    audio = es.MonoLoader(filename=str(input_path), sampleRate=44100)()
    if len(audio) == 0:
        raise ValueError(f"No audio samples were loaded from {input_path}")

    bpm, beats, confidence, _, _ = es.RhythmExtractor2013(method="multifeature")(
        audio
    )
    key, scale, strength = es.KeyExtractor()(audio)

    print(f"Input: {input_path}")
    print(f"BPM: {bpm:.2f} (confidence: {confidence:.2f})")
    print(f"Detected beats: {len(beats)}")
    print(f"Key: {key} {scale} (strength: {strength:.2f})")

    if output_path is not None:
        features, _ = es.MusicExtractor(
            lowlevelStats=["mean", "stdev"],
            rhythmStats=["mean", "stdev"],
            tonalStats=["mean", "stdev"],
        )(str(input_path))
        print(f"MusicExtractor BPM: {features['rhythm.bpm']:.2f}")
        print(f"Danceability: {features['rhythm.danceability']:.2f}")
        print(
            "MusicExtractor key: "
            f"{features['tonal.key_edma.key']} {features['tonal.key_edma.scale']}"
        )
        print(
            f"Integrated loudness: "
            f"{features['lowlevel.loudness_ebu128.integrated']:.2f} LUFS"
        )
        es.YamlOutput(filename=str(output_path), format="json")(features)
        print(f"Metadata JSON: {output_path}")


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
            "See Essentia/README.md for Linux/WSL setup.\n",
        )
    analyze_audio(input_path, output_path)


if __name__ == "__main__":
    main()
