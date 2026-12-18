# Basic Pitch transcription

Run the transcription script from PowerShell in the project directory:

```powershell
.\.venv-basic-pitch\Scripts\python.exe BasicPitch\analyze_basic_pitch.py
```

By default it analyzes `Audio3.wav`. To use another file:

```powershell
.\.venv-basic-pitch\Scripts\python.exe BasicPitch\analyze_basic_pitch.py Intro.wav
```

The script prints a list of estimated notes. Overlapping time ranges indicate
simultaneous notes. Estimates may include missed or extra notes.

To recreate the environment, use Python 3.11:

```powershell
py -3.11 -m venv .venv-basic-pitch
.\.venv-basic-pitch\Scripts\python.exe -m pip install -r requirements-basic-pitch.txt
```
