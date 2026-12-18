# Essentia analysis

The scripts use the WAV named by `audio_file_name` in the root `config.py`
(`AudioFiles/Audio3.wav` initially) unless an input path is provided.
The analysis script estimates BPM and musical key. Optionally, it uses MusicExtractor
to save aggregate audio features to JSON. These are track-level estimates,
not transcription of simultaneous guitar notes.

The current Windows virtual environment does not include Essentia. One option
is Ubuntu under WSL with Python 3.14 and the Linux Essentia wheel. A separate
`.venv-essentia` environment has been set up in this project for WSL. From
PowerShell in the project directory, run:

```powershell
wsl.exe -d Ubuntu -- .venv-essentia/bin/python Essentia/analyze_essentia.py
```

To set up the environment on another machine, install Python 3.14 with its
`venv` support in Ubuntu, then run from the project directory in an Ubuntu
terminal:

```bash
python3.14 -m venv .venv-essentia
.venv-essentia/bin/python -m pip install "essentia==2.1b6.dev1438"
.venv-essentia/bin/python Essentia/analyze_essentia.py
```

To analyze a different file and save its metadata:

```bash
.venv-essentia/bin/python Essentia/analyze_essentia.py AudioFiles/Audio3.wav --json Essentia/analysis.json
```

The JSON output path must not already exist. BPM, key, and danceability can be
unreliable for short recordings or isolated notes. The JSON file contains
aggregated MusicExtractor features, not per-frame features or TensorFlow model
predictions.

## Multipitch guitar note estimates

`analyze_multipitch.py` estimates overlapping notes with Essentia's
`MultiPitchMelodia` or `MultiPitchKlapuri`. From PowerShell, analyze
the configured WAV with:

```powershell
wsl.exe -d Ubuntu -- .venv-essentia/bin/python Essentia/analyze_multipitch.py
wsl.exe -d Ubuntu -- .venv-essentia/bin/python Essentia/analyze_multipitch.py AudioFiles/Audio3.wav --method klapuri
```

The output is a list of notes with start and end times in seconds; overlapping
times indicate simultaneous notes. The methods estimate pitches independently
and may miss notes or mistake harmonics for notes, particularly on guitar.
The times are approximate pitch-contour boundaries, not exact pluck or release
times. Brief estimates under 0.1 seconds are discarded and gaps up to 0.05
seconds are joined. Quiet frames are excluded below `--min-rms-db` (default
`-35`, relative to the loudest frame); use a lower value to include quieter
notes, at the risk of more noise.
