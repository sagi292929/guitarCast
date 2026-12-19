# TorchAudio note detection

From PowerShell in the project directory, analyze `Audio3.wav` with:

```powershell
.\.venv\Scripts\python.exe AudioAnalizers\Torchaudio\analyze_torchaudio.py AudioFiles\Audio3.wav
```

The shorter command below analyzes `Audio3.wav` with all features:

```powershell
.\.venv\Scripts\python.exe AudioAnalizers\Torchaudio\analyze_torchaudio.py
```

Provide a different file path to analyze another recording. Unlike the other
analyzers, this script defaults to `Audio3.wav`, not the WAV in `config.py`.
Install the project's Python dependencies with `pip install -r requirements.txt`.
SoundFile decodes the audio; TorchAudio resamples it and estimates pitch.

The script appends a JSON report to `Reporter/report.log` with approximate
start and end times in seconds, note names and octaves.
It estimates one pitch at a time, so it
cannot transcribe simultaneous notes or reliably distinguish repeated
pluckings of the same pitch. Harmonics, noise, and the short frame window can
also cause incorrect estimates. Runs shorter than 0.1 seconds are discarded.
Frames quieter than 35 dB below the loudest frame are excluded; adjust this
with `--min-rms-db` (for example, `--min-rms-db -45`).

All per-note features are calculated by default. Select only certain features
with `--features`, or skip all optional features with `--no-features`:

```powershell
.\.venv\Scripts\python.exe AudioAnalizers\Torchaudio\analyze_torchaudio.py AudioFiles\Audio3.wav --features rms peak spectral-centroid mfcc
.\.venv\Scripts\python.exe AudioAnalizers\Torchaudio\analyze_torchaudio.py --no-features
```

Available names are `rms`, `peak`, `spectrogram`, `mel-spectrogram`,
`spectral-centroid`, and `mfcc`. Unselected fields are `None`. All features
are calculated from the mono signal resampled to 11,025 Hz over each estimated
note interval. RMS and peak are linear sample amplitudes, not calibrated
loudness in dB. The existing `amplitude` field remains reserved for Basic
Pitch's model-derived amplitude.

The spectrogram is a time-averaged 257-bin power spectrum; the mel-spectrogram
is a time-averaged 64-band mel power spectrum. The spectral centroid is the
mean magnitude-weighted frequency in Hz, and `mfcc` contains 13 time-averaged
coefficients computed from a log-mel spectrum. These use a 512-sample FFT and
128-sample hop. Spectral vectors can make the report long. None of
these features identify speech or separate overlapping notes.
