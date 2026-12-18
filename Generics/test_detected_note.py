import sys
import types
import unittest
from unittest.mock import patch

from BasicPitch import analyze_basic_pitch
from Essentia import analyze_multipitch
from Generics.detected_note import DetectedNote
from Librosa import analyze_librosa


class DetectedNoteTests(unittest.TestCase):
    def test_analyzers_share_type(self):
        self.assertIs(analyze_basic_pitch.DetectedNote, DetectedNote)
        self.assertIs(analyze_multipitch.DetectedNote, DetectedNote)
        self.assertIs(analyze_librosa.DetectedNote, DetectedNote)

    def test_amplitude_defaults_to_unavailable(self):
        self.assertIsNone(DetectedNote(0.0, 1.0, "A", 2).amplitude)
        notes = analyze_multipitch.pitches_to_notes([[110.0]] * 20, 1.0)
        self.assertEqual(len(notes), 1)
        self.assertIsNone(notes[0].amplitude)

    def test_basic_pitch_preserves_note_amplitude(self):
        package = types.ModuleType("basic_pitch")
        inference = types.ModuleType("basic_pitch.inference")
        inference.predict = lambda _: (None, None, [
            (0.1, 0.9, 69, 0.42, None),
            (1.0, 1.9, 70, 0.55, None),
            (2.0, 2.9, 71, 0.56, None),
        ])
        with patch.dict(sys.modules, {"basic_pitch": package, "basic_pitch.inference": inference}):
            notes = analyze_basic_pitch.analyze_audio("example.wav")
        self.assertEqual(notes, [DetectedNote(2.0, 2.9, "B", 4, 0.56)])

    def test_amplitude_filter_excludes_missing_amplitudes(self):
        notes = [
            DetectedNote(0.0, 1.0, "A", 2),
            DetectedNote(1.0, 2.0, "B", 2, 0.55),
            DetectedNote(2.0, 3.0, "C", 3, 0.56),
        ]
        self.assertEqual(analyze_basic_pitch.filter_amplitude(notes), [notes[2]])


if __name__ == "__main__":
    unittest.main()
