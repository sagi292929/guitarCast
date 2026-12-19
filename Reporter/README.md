# Note reports

The Basic Pitch, Librosa, Essentia multipitch and TorchAudio command-line
analyzers save results to `Reporter/report.log` without printing the report
to the console. The file is a JSON array of runs. Each run has one `run at`
timestamp in local time with its UTC offset, a run ID, the input file, and an
`analyses` array. A `main.py` invocation creates one run and groups the
successful analyzer results under it; a standalone analyzer creates a run
containing only its own result. An analysis contains an engine and `notes`;
each note includes every `DetectedAudioEvent` field, with unavailable values
represented as `null`. Essentia tempo-and-key results instead contain track-level
BPM, beat count, key, scale, and confidence values. Existing reports retain their
old format. The file is ignored by Git and can be deleted when no longer needed.

The shared function `Reporter.reporter.report_notes(engine, notes, input_path)`
can be used by other note analyzers. Runs must not write the report
simultaneously. Use `start_run(input_path)` and pass the returned `run_id`
to `report_notes` or `report_analysis` to group results. An invalid existing
report or an I/O failure raises an error
rather than discarding previous results.
