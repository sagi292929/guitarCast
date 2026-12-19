# Essentia analysis

The scripts use the WAV named by `default_audio_file_name` in the root `config.py`
(`AudioFiles/Audio3.wav` initially) unless an input path is provided.
The analysis script estimates BPM and musical key. Optionally, it uses MusicExtractor
to save aggregate audio features to JSON. These are track-level estimates,
not transcription of simultaneous guitar notes. The tempo and key results are
appended to `Reporter/report.log`.
The key extractor estimates tuning from tonal spectral peaks and uses that
frequency with a matching 44,100 Hz sample rate. The report includes
`tuning_frequency_hz` and `tuning_source`; silence or audio with no sufficiently
tonal peaks uses 440 Hz with `tuning_source` set to `fallback`. Estimation may
be unreliable for noisy audio, chords, and strong harmonics. Tempo limits and
the key profile remain Essentia's defaults; no clip-specific tuning is assumed.

The current Windows virtual environment does not include Essentia. One option
is Ubuntu under WSL with Python 3.14 and the Linux Essentia wheel. A separate
`.venv-essentia` environment has been set up in this project for WSL. From
PowerShell in the project directory, run:

```powershell
wsl.exe -d Ubuntu -- .venv-essentia/bin/python AudioAnalizers/Essentia/analyze_essentia.py
```

To set up the environment on another machine, install Python 3.14 with its
`venv` support in Ubuntu, then run from the project directory in an Ubuntu
terminal:

```bash
python3.14 -m venv .venv-essentia
.venv-essentia/bin/python -m pip install "essentia==2.1b6.dev1438"
.venv-essentia/bin/python AudioAnalizers/Essentia/analyze_essentia.py
```

To analyze a different file and save its metadata:

```bash
.venv-essentia/bin/python AudioAnalizers/Essentia/analyze_essentia.py AudioFiles/Audio3.wav --json AudioAnalizers/Essentia/output.json
```

The JSON output path must not already exist. BPM, key, and danceability can be
unreliable for short recordings or isolated notes. The JSON file contains
aggregated MusicExtractor features, not per-frame features or TensorFlow model
predictions.

## Multipitch guitar note estimates

`analyze_multipitch.py` estimates overlapping notes with Essentia's
`MultiPitchMelodia`. From PowerShell, analyze
the configured WAV with:

```powershell
wsl.exe -d Ubuntu -- .venv-essentia/bin/python AudioAnalizers/Essentia/analyze_multipitch.py
wsl.exe -d Ubuntu -- .venv-essentia/bin/python AudioAnalizers/Essentia/analyze_multipitch.py AudioFiles/Audio3.wav
```

The output is a JSON report appended to `Reporter/report.log`, containing notes
with start and end times in seconds; overlapping
times indicate simultaneous notes. The method estimates pitches independently
and may miss notes or mistake harmonics for notes, particularly on guitar.
The times are approximate pitch-contour boundaries, not exact pluck or release
times. Brief estimates under 0.1 seconds are discarded and gaps up to 0.05
seconds are joined. Quiet frames are excluded below `--min-rms-db` (default
`-35`, relative to the loudest frame); use a lower value to include quieter
notes, at the risk of more noise.
Melodia uses a 44,100 Hz sample rate, 2,048-sample frames, a 256-sample hop,
and a 70–1,400 Hz pitch range. Its minimum contour duration is 100 ms and
time continuity is 50 ms; octave filtering uses 3 iterations and harmonic
weight 0.8. The peak frame and magnitude thresholds use Essentia defaults
(0.9 and 40 dB). The separate post-processing duration and gap limits above
still apply.
