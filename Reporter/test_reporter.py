import contextlib
from dataclasses import asdict
from datetime import datetime
import io
import json
from pathlib import Path
import tempfile
import unittest

from Generics.detected_audio_event import DetectedAudioEvent
from Reporter.reporter import report_analysis, report_notes, start_run


class ReporterTests(unittest.TestCase):
    def test_multiple_reports_preserve_all_note_fields(self):
        note = DetectedAudioEvent(0.1, 0.9, "A", 4, rms_amplitude=0.25, mfcc=[1.0, 2.0])
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "report.log"
            previous = {"engine": "Existing", "notes": []}
            path.write_text(json.dumps([previous]), encoding="utf-8")
            output = io.StringIO()
            with contextlib.redirect_stdout(output):
                run_id = start_run("first.wav", path)
                report_notes("Librosa", [note], "first.wav", path, run_id=run_id)
                report_notes("Torchaudio", [], "first.wav", path, run_id=run_id)
                report_notes("Torchaudio", [], "second.wav", path)
            reports = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(reports[0], previous)
        for report in reports[1:]:
            self.assertEqual(next(iter(report)), "run at")
            self.assertIsNotNone(datetime.fromisoformat(report["run at"]).utcoffset())
        self.assertEqual(reports[1]["input_file"], "first.wav")
        self.assertEqual(reports[1]["run_id"], run_id)
        self.assertEqual(reports[1]["analyses"], [
            {"engine": "Librosa", "notes": [asdict(note)]},
            {"engine": "Torchaudio", "notes": []},
        ])
        self.assertEqual(reports[2]["input_file"], "second.wav")
        self.assertEqual(reports[2]["analyses"], [{"engine": "Torchaudio", "notes": []}])
        self.assertNotIn("run at", reports[1]["analyses"][0])
        self.assertEqual(output.getvalue(), "")

    def test_invalid_existing_report_is_not_overwritten(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "report.log"
            for content in ('{"unexpected": true}', 'invalid json'):
                with self.subTest(content=content):
                    path.write_text(content, encoding="utf-8")
                    with self.assertRaises(ValueError):
                        report_notes("Librosa", [], "input.wav", path)
                    self.assertEqual(path.read_text(encoding="utf-8"), content)

    def test_nonfinite_values_are_rejected_without_overwriting_report(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "report.log"
            path.write_text("[]", encoding="utf-8")
            with self.assertRaises(ValueError):
                report_notes("Librosa", [DetectedAudioEvent(float("nan"), 1, "A", 4)], "a.wav", path)
            self.assertEqual(path.read_text(encoding="utf-8"), "[]")

    def test_track_analysis_is_saved(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "report.log"
            report_analysis("Essentia tempo and key", "a.wav", {"bpm": 120.0, "key": "C"}, path)
            report = json.loads(path.read_text(encoding="utf-8"))[0]
        self.assertEqual(report["analyses"], [
            {"engine": "Essentia tempo and key", "bpm": 120.0, "key": "C"}
        ])

    def test_missing_run_is_not_created_or_overwritten(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "report.log"
            path.write_text("[]", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Report run not found"):
                report_notes("Librosa", [], "a.wav", path, run_id="missing")
            self.assertEqual(path.read_text(encoding="utf-8"), "[]")

    def test_empty_log_can_start_a_run(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "report.log"
            path.write_text("", encoding="utf-8")
            run_id = start_run("a.wav", path)
            reports = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(reports[0]["run_id"], run_id)
        self.assertEqual(reports[0]["analyses"], [])


if __name__ == "__main__":
    unittest.main()
