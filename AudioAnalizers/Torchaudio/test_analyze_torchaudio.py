import math
import contextlib
import io
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import soundfile as sf
import torch

from Generics.detected_audio_event import DetectedAudioEvent
from AudioAnalizers.Torchaudio import analyze_torchaudio as analyzer


class TorchAudioTests(unittest.TestCase):
    def test_cli_defaults_to_audio3_and_all_features(self):
        with (
            patch.object(sys, "argv", ["analyzer"]),
            patch.object(analyzer, "analyze_audio", return_value=[]) as analyze,
            patch.object(analyzer, "report_notes") as report,
            contextlib.redirect_stdout(io.StringIO()),
        ):
            analyzer.main()
        analyze.assert_called_once_with(
            analyzer.DEFAULT_AUDIO_PATH.resolve(), min_rms_db=-35.0, features=analyzer.FEATURES
        )
        report.assert_called_once_with("Torchaudio", [], analyzer.DEFAULT_AUDIO_PATH.resolve(), run_id=None)

    def test_cli_input_and_feature_overrides(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "other.wav"
            path.touch()
            for arguments, expected in (
                (["--features", "rms", "peak"], ["rms", "peak"]),
                (["--no-features"], ()),
            ):
                with (
                    self.subTest(arguments=arguments),
                    patch.object(sys, "argv", ["analyzer", str(path), *arguments]),
                    patch.object(analyzer, "analyze_audio", return_value=[]) as analyze,
                    patch.object(analyzer, "report_notes") as report,
                    contextlib.redirect_stdout(io.StringIO()),
                ):
                    analyzer.main()
                analyze.assert_called_once_with(path.resolve(), min_rms_db=-35.0, features=expected)
                report.assert_called_once_with("Torchaudio", [], path.resolve(), run_id=None)

    def test_grouping_filters_short_notes_and_inaudible_frames(self):
        frequencies = [440.0] * 6 + [440.0] * 3 + [493.88] * 2 + [523.25] * 6
        audible = [True] * 6 + [False] * 3 + [True] * 8
        notes = analyzer.pitches_to_notes(frequencies, audible, 1.0)
        self.assertEqual(
            notes,
            [
                DetectedAudioEvent(0.0, 0.12, "A", 4),
                DetectedAudioEvent(0.22, 0.341, "C", 5),
            ],
        )

    def test_sine_wave_and_silence(self):
        sample_rate = 16000
        time = torch.arange(sample_rate, dtype=torch.float32) / sample_rate
        waveform = 0.5 * torch.sin(2 * math.pi * 440 * time)
        waveform[: sample_rate // 5] = 0
        waveform[-sample_rate // 5 :] = 0
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "sine.wav"
            sf.write(path, waveform.numpy(), sample_rate)
            notes = analyzer.analyze_audio(path, features=("rms", "peak"))
        self.assertTrue(any(note.note == "A" and note.octave_number == 4 for note in notes))
        self.assertTrue(all(0.15 <= note.start < note.end <= 0.85 for note in notes))
        self.assertTrue(all(note.rms_amplitude is not None for note in notes))
        self.assertTrue(all(note.peak_amplitude is not None for note in notes))
        self.assertTrue(all(note.mfcc is None for note in notes))

    def test_silent_short_audio_has_no_notes(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "silence.wav"
            sf.write(path, [0.0] * 20, 16000)
            self.assertEqual(analyzer.analyze_audio(path), [])

    def test_selected_features_on_sine_wave(self):
        sample_rate = analyzer.SAMPLE_RATE
        time = torch.arange(sample_rate, dtype=torch.float32) / sample_rate
        waveform = 0.5 * torch.sin(2 * math.pi * 440 * time)
        note = DetectedAudioEvent(0.0, 1.0, "A", 4)
        analyzer.add_note_features([note], waveform, analyzer.FEATURES)
        self.assertAlmostEqual(note.rms_amplitude, 0.5 / math.sqrt(2), places=4)
        self.assertAlmostEqual(note.peak_amplitude, 0.5, places=4)
        self.assertEqual(len(note.spectrogram), 257)
        self.assertEqual(len(note.mel_spectrogram), 64)
        self.assertEqual(len(note.mfcc), 13)
        self.assertAlmostEqual(
            note.spectrogram.index(max(note.spectrogram)) * sample_rate / analyzer.N_FFT,
            440,
            delta=sample_rate / analyzer.N_FFT,
        )
        self.assertTrue(all(math.isfinite(value) for value in note.spectrogram))
        self.assertTrue(all(math.isfinite(value) for value in note.mel_spectrogram))
        self.assertTrue(all(math.isfinite(value) for value in note.mfcc))
        self.assertAlmostEqual(note.spectral_centroid_hz, 440, delta=30)
        self.assertIsNone(note.amplitude)

    def test_features_are_opt_in_and_reject_unknown_names(self):
        note = DetectedAudioEvent(0.0, 0.2, "A", 4)
        waveform = torch.ones(analyzer.SAMPLE_RATE // 5)
        analyzer.add_note_features([note], waveform, ("peak",))
        self.assertEqual(note.peak_amplitude, 1.0)
        self.assertIsNone(note.rms_amplitude)
        self.assertIsNone(note.spectrogram)
        self.assertIsNone(note.mel_spectrogram)
        self.assertIsNone(note.spectral_centroid_hz)
        self.assertIsNone(note.mfcc)
        with self.assertRaisesRegex(ValueError, "Unknown features"):
            analyzer.add_note_features([note], waveform, ("unknown",))


if __name__ == "__main__":
    unittest.main()
