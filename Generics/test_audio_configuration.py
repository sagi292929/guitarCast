import contextlib
import io
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest.mock import patch
from contextlib import nullcontext

import config
from Audio import analyze_audio
from AudioAnalizers.BasicPitch import analyze_basic_pitch
from AudioAnalizers.Essentia import analyze_essentia, analyze_multipitch
from AudioAnalizers.Librosa import analyze_librosa


class AudioConfigurationTests(unittest.TestCase):
    def test_configured_name_is_relative_to_audio_files(self):
        with patch.object(config, "default_audio_file_name", "example"):
            self.assertEqual(
                config.default_audio_path(),
                Path(config.__file__).resolve().parent / "AudioFiles" / "example.wav",
            )

    def test_all_analyzers_use_configured_default_and_accept_override(self):
        modules = (
            analyze_audio,
            analyze_basic_pitch,
            analyze_essentia,
            analyze_multipitch,
            analyze_librosa,
        )
        with tempfile.TemporaryDirectory() as directory:
            configured = Path(directory) / "configured.wav"
            override = Path(directory) / "override.wav"
            configured.touch()
            override.touch()
            essentia = types.ModuleType("essentia")
            essentia.__path__ = []
            standard = types.ModuleType("essentia.standard")
            essentia.standard = standard
            for module in modules:
                for supplied in (False, True):
                    with self.subTest(module=module.__name__, override=supplied):
                        args = ["analyzer"]
                        if supplied:
                            args.append(str(override))
                        report_patch = (
                            patch.object(module, "report_notes")
                            if hasattr(module, "report_notes")
                            else nullcontext()
                        )
                        with (
                            patch.object(module, "default_audio_path", return_value=configured) as default,
                            patch.object(module, "analyze_audio", return_value=[]) as analyze,
                            report_patch as report,
                            patch.object(sys, "argv", args),
                            patch.dict(sys.modules, {
                                "essentia": essentia,
                                "essentia.standard": standard,
                            }),
                            contextlib.redirect_stdout(io.StringIO()),
                        ):
                            module.main()
                        self.assertEqual(
                            analyze.call_args.args[0], override if supplied else configured
                        )
                        self.assertEqual(default.call_count, 0 if supplied else 1)
                        if report is not None:
                            engine_names = {
                                analyze_basic_pitch: "BasicPitch",
                                analyze_multipitch: "Essentia multipitch melodia",
                                analyze_librosa: "Librosa",
                            }
                            report.assert_called_once_with(
                                engine_names[module],
                                [],
                                override if supplied else configured,
                                run_id=None,
                            )


if __name__ == "__main__":
    unittest.main()
