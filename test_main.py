import contextlib
import io
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

import main


class MainTests(unittest.TestCase):
    def test_resolve_filename_and_explicit_path(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "AudioFiles").mkdir()
            audio = root / "AudioFiles" / "song.wav"
            audio.touch()
            with patch.object(main, "PROJECT_ROOT", root):
                self.assertEqual(main.resolve_audio_path("song"), audio)
                self.assertEqual(main.resolve_audio_path("song.wav"), audio)
                self.assertEqual(main.resolve_audio_path(str(audio)), audio)

    def test_failure_does_not_stop_later_analyzers(self):
        calls = []

        def commands(_):
            yield "first", lambda: ["first"]
            yield "missing", lambda: ["missing"]
            yield "last", lambda: ["last"]

        def run(command, **kwargs):
            calls.append(command[0])
            if command[0] == "missing":
                raise FileNotFoundError("missing interpreter")
            return subprocess.CompletedProcess(command, 2 if command[0] == "first" else 0)

        output = io.StringIO()
        with (
            patch.object(main, "analyzer_commands", commands),
            patch.object(main.subprocess, "run", run),
            contextlib.redirect_stdout(output),
        ):
            failures = main.run_analyzers(Path("song.wav"), "run123")
        self.assertEqual(calls, ["first", "missing", "last"])
        self.assertEqual(output.getvalue(), "first start...\nmissing start...\nlast start...\n")
        self.assertEqual(failures, [("first", "exit code 2"), ("missing", "missing interpreter")])

    def test_main_reports_failure_and_rejects_missing_input(self):
        with tempfile.TemporaryDirectory() as directory:
            audio = Path(directory) / "song.wav"
            audio.touch()
            error = io.StringIO()
            with (
                patch.object(main, "run_analyzers", return_value=[("Librosa", "failed")]) as run,
                patch.object(main, "start_run", return_value="run123") as start,
                contextlib.redirect_stderr(error),
            ):
                self.assertEqual(main.main([str(audio)]), 1)
            start.assert_called_once_with(audio.resolve())
            run.assert_called_once_with(audio.resolve(), "run123")
            self.assertIn("Librosa failed: failed", error.getvalue())
            with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                main.main([str(audio.parent / "missing.wav")])

    def test_commands_forward_same_input_to_all_analyzers(self):
        path = Path("C:\\music folder\\song.wav")
        with (
            patch.object(main.sys, "platform", "win32"),
            patch.object(main, "wsl_path", side_effect=lambda value: "/wsl/" + Path(value).name),
        ):
            commands = [(name, build()) for name, build in main.analyzer_commands(path)]
        self.assertEqual(len(commands), 5)
        self.assertEqual(
            [name for name, _ in commands],
            ["BasicPitch", "Essentia tempo and key", "Essentia multipitch", "Librosa", "Torchaudio"],
        )
        self.assertEqual(commands[0][1][-1], str(path))
        self.assertEqual(commands[1][1][-1], "/wsl/" + path.name)
        self.assertEqual(commands[2][1][-1], "/wsl/" + path.name)
        self.assertEqual(commands[3][1][-1], str(path))
        self.assertEqual(commands[4][1][-1], str(path))

    def test_wsl_path_passes_forward_slashes_to_wslpath(self):
        windows_path = Path("C:\\music folder\\song.wav")
        with patch.object(main.subprocess, "run") as run:
            run.return_value.stdout = "/mnt/c/music folder/song.wav\n"
            self.assertEqual(main.wsl_path(windows_path), "/mnt/c/music folder/song.wav")
        self.assertEqual(run.call_args.args[0][-1], windows_path.as_posix())


if __name__ == "__main__":
    unittest.main()
