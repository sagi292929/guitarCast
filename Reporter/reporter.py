"""Persist JSON reports of detected notes."""

from dataclasses import asdict
from datetime import datetime
import json
import os
from pathlib import Path
import tempfile
from uuid import uuid4


REPORT_PATH = Path(__file__).resolve().parent / "report.log"


def _read_reports(path):
    if path.exists():
        with path.open(encoding="utf-8") as file:
            content = file.read()
        if not content.strip():
            return []
        reports = json.loads(content)
        if not isinstance(reports, list):
            raise ValueError(f"Report file must contain a JSON array: {path}")
        return reports
    return []


def _write_reports(path, reports):
    temporary_path = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=path.parent, delete=False
        ) as file:
            temporary_path = Path(file.name)
            json.dump(reports, file, indent=2, allow_nan=False)
            file.write("\n")
        os.replace(temporary_path, path)
    finally:
        if temporary_path is not None and temporary_path.exists():
            temporary_path.unlink()


def start_run(input_path, report_path=None):
    """Create a run shared by the sequential analyzers and return its ID."""
    path = Path(report_path) if report_path is not None else REPORT_PATH
    reports = _read_reports(path)
    run_id = uuid4().hex
    reports.append({
        "run at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "run_id": run_id,
        "input_file": str(input_path),
        "analyses": [],
    })
    _write_reports(path, reports)
    return run_id


def report_analysis(engine, input_path, data, report_path=None, run_id=None):
    """Append an analysis to its run, or create a run for a standalone analysis."""
    path = Path(report_path) if report_path is not None else REPORT_PATH
    reports = _read_reports(path)
    if run_id is None:
        run = {
            "run at": datetime.now().astimezone().isoformat(timespec="seconds"),
            "run_id": uuid4().hex,
            "input_file": str(input_path),
            "analyses": [],
        }
        reports.append(run)
    else:
        matches = [item for item in reports if isinstance(item, dict) and item.get("run_id") == run_id]
        if len(matches) != 1 or not isinstance(matches[0].get("analyses"), list):
            raise ValueError(f"Report run not found or invalid: {run_id}")
        run = matches[0]
    run["analyses"].append({"engine": engine, **data})
    _write_reports(path, reports)


def report_notes(engine, notes, input_path, report_path=None, run_id=None):
    """Append detected events to the report file."""
    report_analysis(
        engine, input_path, {"notes": [asdict(note) for note in notes]}, report_path, run_id
    )
