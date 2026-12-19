#!/usr/bin/env python

"""Estimate a monophonic melody using TorchAudio pitch tracking."""

import argparse
import math
from pathlib import Path
import sys

import soundfile as sf
import torch
import torch.nn.functional as F
import torchaudio


PROJECT_ROOT = Path(__file__).resolve().parents[2]
if __package__ in (None, ""):
    sys.path.insert(0, str(PROJECT_ROOT))

from Generics.detected_audio_event import DetectedAudioEvent
from Reporter.reporter import report_notes


SAMPLE_RATE = 11025
FRAME_TIME = 0.02
FRAME_SIZE = math.ceil(SAMPLE_RATE * FRAME_TIME)
SMOOTHING_FRAMES = 5
MIN_DURATION = 0.1
PITCH_NAMES = ("C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B")
FEATURES = ("rms", "peak", "spectrogram", "mel-spectrogram", "spectral-centroid", "mfcc")
DEFAULT_AUDIO_PATH = PROJECT_ROOT / "AudioFiles" / "Audio3.wav"
N_FFT = 512
HOP_LENGTH = 128
N_MELS = 64
N_MFCC = 13


def pitches_to_notes(frequencies, audible, duration):
    """Group consecutive audible frames of the same pitch into notes."""
    notes = []
    current_pitch = None
    start_frame = 0
    frame_seconds = FRAME_SIZE / SAMPLE_RATE

    def finish(end_frame):
        if current_pitch is None:
            return
        start = start_frame * frame_seconds
        end = min(duration, end_frame * frame_seconds)
        if end - start >= MIN_DURATION:
            notes.append(
                DetectedAudioEvent(
                    start=round(start, 3),
                    end=round(end, 3),
                    note=PITCH_NAMES[current_pitch % 12],
                    octave_number=current_pitch // 12 - 1,
                )
            )

    for index, (frequency, is_audible) in enumerate(zip(frequencies, audible)):
        frequency = float(frequency)
        pitch = None
        if is_audible and math.isfinite(frequency) and frequency > 0:
            pitch = round(69 + 12 * math.log2(frequency / 440))
        if pitch != current_pitch:
            finish(index)
            current_pitch = pitch
            start_frame = index

    finish(len(frequencies))
    return notes


def add_note_features(notes, waveform, features):
    """Measure requested features within each detected note's time interval."""
    features = set(features)
    unknown = features.difference(FEATURES)
    if unknown:
        raise ValueError(f"Unknown features: {', '.join(sorted(unknown))}")
    if not features or not notes:
        return

    needs_spectrum = bool(features & {"spectrogram", "mel-spectrogram", "spectral-centroid"})
    spectrum_transform = (
        torchaudio.transforms.Spectrogram(n_fft=N_FFT, hop_length=HOP_LENGTH, power=1.0)
        if needs_spectrum else None
    )
    mel_transform = (
        torchaudio.transforms.MelScale(
            n_mels=N_MELS, sample_rate=SAMPLE_RATE, n_stft=N_FFT // 2 + 1
        )
        if "mel-spectrogram" in features else None
    )
    mfcc_transform = (
        torchaudio.transforms.MFCC(
            sample_rate=SAMPLE_RATE,
            n_mfcc=N_MFCC,
            log_mels=True,
            melkwargs={"n_fft": N_FFT, "hop_length": HOP_LENGTH, "n_mels": N_MELS},
        )
        if "mfcc" in features else None
    )

    for note in notes:
        start = max(0, round(note.start * SAMPLE_RATE))
        end = min(waveform.numel(), round(note.end * SAMPLE_RATE))
        segment = waveform[start:end]
        if segment.numel() == 0:
            raise ValueError(f"Detected note has an empty audio interval: {note}")

        if "rms" in features:
            note.rms_amplitude = float(segment.square().mean().sqrt())
        if "peak" in features:
            note.peak_amplitude = float(segment.abs().max())
        if spectrum_transform is not None:
            magnitude = spectrum_transform(segment)
            if "spectrogram" in features:
                note.spectrogram = magnitude.square().mean(dim=-1).tolist()
            if mel_transform is not None:
                note.mel_spectrogram = mel_transform(magnitude.square()).mean(dim=-1).tolist()
            if "spectral-centroid" in features:
                bins = torch.linspace(0, SAMPLE_RATE / 2, magnitude.shape[0])
                total = magnitude.sum(dim=0)
                centroid = (magnitude * bins[:, None]).sum(dim=0) / total.clamp_min(1e-12)
                note.spectral_centroid_hz = float(centroid.mean())
        if mfcc_transform is not None:
            note.mfcc = mfcc_transform(segment).mean(dim=-1).tolist()


def analyze_audio(input_path, min_rms_db=-35.0, features=()):
    samples, sample_rate = sf.read(str(input_path), dtype="float32", always_2d=True)
    if not len(samples):
        raise ValueError(f"No audio samples were loaded from {input_path}")

    waveform = torch.from_numpy(samples.T.copy()).mean(dim=0)
    duration = waveform.numel() / sample_rate
    if sample_rate != SAMPLE_RATE:
        waveform = torchaudio.functional.resample(waveform, sample_rate, SAMPLE_RATE)

    frame_count = math.ceil(waveform.numel() / FRAME_SIZE)
    padded = F.pad(waveform, (0, frame_count * FRAME_SIZE - waveform.numel()))
    rms = padded.reshape(frame_count, FRAME_SIZE).square().mean(dim=-1).sqrt()
    threshold = rms.max() * 10 ** (min_rms_db / 20)
    audible = rms > threshold

    # TorchAudio's centered median smoother drops the final two pitch frames.
    pitch_input = F.pad(waveform, (0, (SMOOTHING_FRAMES // 2) * FRAME_SIZE))
    frequencies = torchaudio.functional.detect_pitch_frequency(
        pitch_input,
        SAMPLE_RATE,
        frame_time=FRAME_TIME,
        win_length=SMOOTHING_FRAMES,
        freq_low=70,
        freq_high=1400,
    )[:frame_count]
    notes = pitches_to_notes(frequencies, audible, duration)
    add_note_features(notes, waveform, features)
    return notes


def main():
    parser = argparse.ArgumentParser(
        description="Estimate monophonic guitar notes with TorchAudio."
    )
    parser.add_argument(
        "input_file",
        nargs="?",
        type=Path,
        help="audio file to analyze (default: AudioFiles/Audio3.wav)",
    )
    parser.add_argument(
        "--min-rms-db",
        type=float,
        default=-35.0,
        help="minimum frame RMS in dB relative to the loudest frame (default: -35)",
    )
    feature_group = parser.add_mutually_exclusive_group()
    feature_group.add_argument(
        "--features",
        nargs="+",
        choices=FEATURES,
        default=FEATURES,
        help="per-note features to calculate (default: all)",
    )
    feature_group.add_argument(
        "--no-features",
        dest="features",
        action="store_const",
        const=(),
        help="skip the optional per-note features",
    )
    parser.add_argument("--report-run-id", help=argparse.SUPPRESS)
    args = parser.parse_args()
    input_path = (args.input_file if args.input_file is not None else DEFAULT_AUDIO_PATH).resolve()
    if not input_path.is_file():
        parser.error(f"input file does not exist: {input_path}")
    if not math.isfinite(args.min_rms_db) or args.min_rms_db > 0:
        parser.error("--min-rms-db must be a finite number no greater than 0")

    notes = analyze_audio(input_path, min_rms_db=args.min_rms_db, features=args.features)
    report_notes("Torchaudio", notes, input_path, run_id=args.report_run_id)


if __name__ == "__main__":
    main()
