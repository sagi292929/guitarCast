# Basic Pitch transcription

Run the transcription script from PowerShell in the project directory:

```powershell
.\.venv-basic-pitch\Scripts\python.exe AudioAnalizers\BasicPitch\analyze_basic_pitch.py
```

By default it analyzes the WAV named by `default_audio_file_name` in the root
`config.py` (`AudioFiles\Audio3.wav` initially). To use another file:

```powershell
.\.venv-basic-pitch\Scripts\python.exe AudioAnalizers\BasicPitch\analyze_basic_pitch.py AudioFiles\Intro.wav
```

The script appends estimated notes as JSON to `Reporter/report.log`.
Overlapping time ranges indicate
simultaneous notes. Estimates may include missed or extra notes.
Each note's `amplitude` is Basic Pitch's model-derived value (between 0 and 1),
not calibrated loudness. When `isFilterd` is `True` in `config.py`, the script
keeps only notes with amplitude strictly greater than 0.55; this can also
remove genuine quieter notes. When it is `False`, no amplitude filter is applied.
The shared `Generics.detected_audio_event.DetectedAudioEvent` type
also serves the Librosa and Essentia analyzers; they report `amplitude=None`
because they do not estimate the same per-note value.

To recreate the environment, use Python 3.11:

```powershell
py -3.11 -m venv .venv-basic-pitch
.\.venv-basic-pitch\Scripts\python.exe -m pip install -r requirements-basic-pitch.txt
```
