import sys
import types
import unittest
from unittest.mock import patch

import numpy as np

import config
from AudioAnalizers.BasicPitch import analyze_basic_pitch
from AudioAnalizers.Essentia import analyze_multipitch
from Generics.detected_audio_event import DetectedAudioEvent
from AudioAnalizers.Librosa import analyze_librosa


class DetectedAudioEventTests(unittest.TestCase):
    def test_analyzers_share_type(self):
        self.assertIs(analyze_basic_pitch.DetectedAudioEvent, DetectedAudioEvent)
        self.assertIs(analyze_multipitch.DetectedAudioEvent, DetectedAudioEvent)
        self.assertIs(analyze_librosa.DetectedAudioEvent, DetectedAudioEvent)

    def test_amplitude_defaults_to_unavailable(self):
        self.assertIsNone(DetectedAudioEvent(0.0, 1.0, "A", 2).amplitude)
        notes = analyze_multipitch.pitches_to_notes([[110.0]] * 20, 1.0)
        self.assertEqual(len(notes), 1)
        self.assertIsNone(notes[0].amplitude)

    def test_basic_pitch_preserves_note_amplitude(self):
        package = types.ModuleType("basic_pitch")
        inference = types.ModuleType("basic_pitch.inference")
        inference.predict = lambda _: (None, None, [
            (0.1, 0.9, 69, 0.42, None),
            (1.0, 1.9, 70, 0.55, None),
            (2.0, 2.9, np.int64(71), 0.56, None),
        ])
        with (
            patch.dict(sys.modules, {"basic_pitch": package, "basic_pitch.inference": inference}),
            patch.object(config, "isFilterd", True),
        ):
            notes = analyze_basic_pitch.analyze_audio("example.wav")
        self.assertEqual(notes, [DetectedAudioEvent(2.0, 2.9, "B", 4, 0.56)])
        self.assertIs(type(notes[0].octave_number), int)

    def test_basic_pitch_does_not_filter_when_disabled(self):
        package = types.ModuleType("basic_pitch")
        inference = types.ModuleType("basic_pitch.inference")
        inference.predict = lambda _: (None, None, [
            (0.1, 0.9, 69, 0.42, None),
            (1.0, 1.9, 70, 0.55, None),
            (2.0, 2.9, 71, 0.56, None),
        ])
        with (
            patch.dict(sys.modules, {"basic_pitch": package, "basic_pitch.inference": inference}),
            patch.object(config, "isFilterd", False),
            patch.object(analyze_basic_pitch, "filter_amplitude") as filter_notes,
        ):
            notes = analyze_basic_pitch.analyze_audio("example.wav")
        filter_notes.assert_not_called()
        self.assertEqual([note.amplitude for note in notes], [0.42, 0.55, 0.56])

    def test_amplitude_filter_excludes_missing_amplitudes(self):
        notes = [
            DetectedAudioEvent(0.0, 1.0, "A", 2),
            DetectedAudioEvent(1.0, 2.0, "B", 2, 0.55),
            DetectedAudioEvent(2.0, 3.0, "C", 3, 0.56),
        ]
        self.assertEqual(analyze_basic_pitch.filter_amplitude(notes), [notes[2]])


if __name__ == "__main__":
    unittest.main()
