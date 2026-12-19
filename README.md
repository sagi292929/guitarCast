# GuitarCast audio analysis

This project is a **proof of concept** for comparing audio analysis engines.
Detected notes and other estimates may be inaccurate and should not be treated
as ground truth.

## Run

From PowerShell in the project directory, run:

```powershell
.\.venv\Scripts\python.exe main.py Audio3.wav
```

The audio filename is the only required input. An absolute or relative path is
also accepted; if a bare filename is not found in the current directory, it
is looked up in `AudioFiles`. `Audio3` is shorthand for `Audio3.wav` there.
`main.py` passes the same file to each analyzer in sequence, using each
analyzer's default settings. The `default_audio_file_name` setting in
`config.py` is used by some individual scripts, not by `main.py`.

## Analyzers

These are being evaluated at the proof-of-concept stage:

1. **Basic Pitch** estimates notes, including overlapping notes and their
   model-derived amplitudes.
2. **Essentia tempo and key** estimates track-level BPM, beats, key, and scale.
3. **Essentia multipitch** estimates overlapping notes using MultiPitchMelodia.
4. **Librosa** estimates note onsets and a single pitch at a time.
5. **TorchAudio** estimates a single pitch at a time and calculates optional
   acoustic features; all features are enabled by default.

Librosa and TorchAudio use the Python environment running `main.py`. Basic
Pitch uses `.venv-basic-pitch`; Essentia uses `.venv-essentia` in the Ubuntu
WSL distribution on Windows, or a Linux environment on other platforms.
See the analyzer READMEs under `AudioAnalizers` for setup. Each analyzer is
attempted even if an earlier one fails; failures are printed to standard error
and the runner exits with a nonzero status. The console displays each
analyzer's name when it starts.

## Amplitude filter

In `config.py`, set `isFilterd = True` to enable Basic Pitch's amplitude
filter, or `False` to disable it. The filter in `AudioFilters\filters.py`
keeps events with model-derived amplitude strictly greater than `0.55`.
It applies only to Basic Pitch and may remove genuine quieter notes.

## Results

Each invocation of `main.py` creates one entry in the JSON array in
`Reporter\report.log`. Its root contains the input path, a run ID and one local
`run at` timestamp; its `analyses` array holds results from the successful
analyzers. A complete run has five analyses, while a failed analyzer has no
result. Running an analyzer directly creates its own single-analysis run.
Unavailable event fields are `null`. The log is ignored by Git and existing
entries are retained in their original format. Reports are not printed to the
console, although analyzers or dependencies may print progress or warnings.

## Test results

### Test1

| Approx. time | Librosa | Essentia | BasicPitch (main notes) | Likely musical reading |
|---|---|---|---|---|
| ~0.57-1.32s | -- | -- | G#2, E1, A2 (brief) | Count-in / pickup / transient noise |
| ~3.3-5.5s | A2 | G#2 -> A2 -> G#2 | A2, A3, G3 | A minor (brief G# passing/leading tone) |
| ~5.8-7.5s | D3 | D3 | D3, B3 | D minor / D (Dm voicing with B3 color) |
| ~8.2-11.0s | G3 | G3 | G3, E4, E3 | G (or Em/G / G6 feel) |
| ~11.1-13.5s | E2 | E3 / F3 (flutter) | E2, G#2, G#4, D3, E3 | E major / E7 (G# = maj 3rd, D = b7) |
| ~14.7-15.7s | -- | -- | G1, G2, A#0 (truncated) | Tail/noise or outro (log cuts off here) |
