#!/usr/bin/env python

"""Run all audio analyzers sequentially for one input file."""

import argparse
from pathlib import Path
import subprocess
import sys

from Reporter.reporter import start_run

PROJECT_ROOT = Path(__file__).resolve().parent
ANALYZERS = PROJECT_ROOT / "AudioAnalizers"


def resolve_audio_path(value):
    """Accept an existing path or a filename in AudioFiles."""
    path = Path(value).expanduser()
    if path.is_file():
        return path.resolve()
    if len(path.parts) == 1:
        if not path.suffix:
            path = path.with_suffix(".wav")
        path = PROJECT_ROOT / "AudioFiles" / path
    return path.resolve()


def wsl_path(path):
    result = subprocess.run(
        ["wsl.exe", "-d", "Ubuntu", "--", "wslpath", "-a", "-u", path.as_posix()],
        check=True,
        capture_output=True,
        text=True,
        encoding="utf-8",
    )
    converted = result.stdout.strip()
    if not converted:
        raise ValueError(f"WSL could not convert path: {path}")
    return converted


def analyzer_commands(input_path):
    """Yield named commands, constructing WSL paths only when needed."""
    basic_python = PROJECT_ROOT / ".venv-basic-pitch" / (
        "Scripts/python.exe" if sys.platform == "win32" else "bin/python"
    )
    yield "BasicPitch", lambda: [
        str(basic_python), str(ANALYZERS / "BasicPitch" / "analyze_basic_pitch.py"),
        str(input_path),
    ]

    def essentia_command(script):
        if sys.platform == "win32":
            linux_root = wsl_path(PROJECT_ROOT)
            linux_input = wsl_path(input_path)
            return [
                "wsl.exe", "-d", "Ubuntu", "--",
                f"{linux_root}/.venv-essentia/bin/python",
                f"{linux_root}/AudioAnalizers/Essentia/{script}",
                linux_input,
            ]
        return [
            str(PROJECT_ROOT / ".venv-essentia" / "bin" / "python"),
            str(ANALYZERS / "Essentia" / script),
            str(input_path),
        ]

    yield "Essentia tempo and key", lambda: essentia_command("analyze_essentia.py")
    yield "Essentia multipitch", lambda: essentia_command("analyze_multipitch.py")
    yield "Librosa", lambda: [
        sys.executable, str(ANALYZERS / "Librosa" / "analyze_librosa.py"), str(input_path)
    ]
    yield "Torchaudio", lambda: [
        sys.executable, str(ANALYZERS / "Torchaudio" / "analyze_torchaudio.py"), str(input_path)
    ]


def run_analyzers(input_path, run_id):
    failures = []
    for name, build_command in analyzer_commands(input_path):
        print(f"{name} start...", flush=True)
        try:
            command = build_command()
            command.extend(["--report-run-id", run_id])
            completed = subprocess.run(command, cwd=PROJECT_ROOT, check=False)
            if completed.returncode:
                failures.append((name, f"exit code {completed.returncode}"))
        except subprocess.CalledProcessError as error:
            detail = error.stderr.strip() if error.stderr else str(error)
            failures.append((name, detail))
        except (OSError, ValueError) as error:
            failures.append((name, str(error)))
    return failures


def main(argv=None):
    parser = argparse.ArgumentParser(description="Run all audio analyzers in sequence.")
    parser.add_argument(
        "audio_file",
        help="audio path or filename in AudioFiles (the .wav extension is optional)",
    )
    args = parser.parse_args(argv)
    input_path = resolve_audio_path(args.audio_file)
    if not input_path.is_file():
        parser.error(f"input file does not exist: {input_path}")

    run_id = start_run(input_path)
    failures = run_analyzers(input_path, run_id)
    if failures:
        for name, detail in failures:
            print(f"{name} failed: {detail}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
