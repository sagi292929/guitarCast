import importlib.util
import math
from pathlib import Path
import tempfile
import types
import unittest
from unittest.mock import patch
import wave

import numpy as np

from AudioAnalizers.Essentia import analyze_essentia, analyze_multipitch


class MultiPitchTests(unittest.TestCase):
    def test_grouping_uses_selected_hop_size(self):
        notes = analyze_multipitch.pitches_to_notes(
            [[440.0]] * 50 + [[]] * 25 + [[493.88]] * 50,
            duration=1,
            hop_size=128,
        )
        self.assertEqual([(note.note, note.octave_number) for note in notes], [("A", 4), ("B", 4)])
        self.assertAlmostEqual(notes[0].end, 50 * 128 / 44100, delta=0.001)
        self.assertAlmostEqual(notes[1].start, 75 * 128 / 44100, delta=0.001)

    def test_melodia_configuration_and_frame_timing(self):
        audio = np.ones(44100, dtype=np.float32)
        pitches = [[440.0]] * 30 + [[]] * 20 + [[493.88]] * 123
        fake = types.ModuleType("essentia.standard")
        fake.MonoLoader = lambda **kwargs: lambda: audio
        fake.MultiPitchMelodia = unittest.mock.Mock(return_value=lambda _: pitches)
        package = types.ModuleType("essentia")
        package.__path__ = []
        package.standard = fake
        with patch.dict("sys.modules", {"essentia": package, "essentia.standard": fake}):
            notes = analyze_multipitch.analyze_audio("dummy.wav")
        fake.MultiPitchMelodia.assert_called_once_with(
            sampleRate=44100, frameSize=2048, hopSize=256,
            minFrequency=70, maxFrequency=1400, minDuration=100,
            timeContinuity=50, filterIterations=3, harmonicWeight=0.8,
        )
        self.assertEqual(len(notes), 2)
        self.assertEqual((notes[0].start, notes[0].end), (0, 0.174))
        self.assertEqual((notes[1].start, notes[1].end), (0.29, 1))


@unittest.skipUnless(importlib.util.find_spec("essentia"), "Essentia is not installed")
class EssentiaIntegrationTests(unittest.TestCase):
    def test_tuning_estimation_and_silence_fallback(self):
        import essentia.standard as es

        time = np.arange(44100 * 2) / 44100
        for frequency in (440, 450):
            signal = (0.2 * np.sin(2 * math.pi * frequency * time)).astype(np.float32)
            tuning, source = analyze_essentia.estimate_tuning(signal, es)
            self.assertEqual(source, "estimated")
            self.assertAlmostEqual(tuning, frequency, delta=2.0)
        self.assertEqual(analyze_essentia.estimate_tuning(np.zeros(44100, dtype=np.float32), es), (440.0, "fallback"))
        noise = np.random.default_rng(42).normal(0, 0.05, 44100).astype(np.float32)
        self.assertEqual(analyze_essentia.estimate_tuning(noise, es), (440.0, "fallback"))

    def test_multipitch_detects_tone_and_ignores_silence(self):
        sample_rate = 44100
        time = np.arange(sample_rate) / sample_rate
        tone = (0.5 * np.sin(2 * math.pi * 440 * time) * 32767).astype("<i2")
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "tone.wav"
            with wave.open(str(path), "wb") as file:
                file.setnchannels(1)
                file.setsampwidth(2)
                file.setframerate(sample_rate)
                file.writeframes(tone.tobytes())
            notes = analyze_multipitch.analyze_audio(path)
            self.assertTrue(any(note.note == "A" and note.octave_number == 4 for note in notes))
            self.assertTrue(all(0 <= note.start < note.end <= 1 for note in notes))
            with wave.open(str(path), "wb") as file:
                file.setnchannels(1)
                file.setsampwidth(2)
                file.setframerate(sample_rate)
                file.writeframes(np.zeros(sample_rate, dtype="<i2").tobytes())
            self.assertEqual(analyze_multipitch.analyze_audio(path), [])


if __name__ == "__main__":
    unittest.main()
