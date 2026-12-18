import contextlib
import io
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest.mock import patch

import config
from Audio import analyze_audio
from BasicPitch import analyze_basic_pitch
from Essentia import analyze_essentia, analyze_multipitch
from Librosa import analyze_librosa


class AudioConfigurationTests(unittest.TestCase):
    def test_configured_name_is_relative_to_audio_files(self):
        with patch.object(config, "audio_file_name", "example"):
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
                        with (
                            patch.object(module, "default_audio_path", return_value=configured) as default,
                            patch.object(module, "analyze_audio", return_value=[]) as analyze,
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


if __name__ == "__main__":
    unittest.main()
