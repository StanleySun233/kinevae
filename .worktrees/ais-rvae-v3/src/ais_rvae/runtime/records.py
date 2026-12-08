from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from pathlib import Path


def _write_json_atomic(path: Path, value: dict) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True))
    os.replace(temporary, path)


def create_record(directory: Path, lineage: dict) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    lineage_path = directory / "lineage.json"
    if lineage_path.exists():
        resume_record(directory, lineage)
        return
    _write_json_atomic(lineage_path, lineage)
    _write_json_atomic(
        directory / "status.json",
        {"state": "running", "started_at": datetime.now(timezone.utc).isoformat()},
    )


def reserve_record(directory: Path, lineage: dict) -> None:
    try:
        directory.mkdir(parents=True, exist_ok=False)
    except FileExistsError as error:
        raise FileExistsError(f"artifact directory already reserved: {directory}") from error
    _write_json_atomic(directory / "lineage.json", lineage)
    _write_json_atomic(
        directory / "status.json",
        {"state": "running", "started_at": datetime.now(timezone.utc).isoformat()},
    )


def resume_record(directory: Path, lineage: dict) -> dict:
    recorded = json.loads((directory / "lineage.json").read_text())
    if recorded != lineage:
        changed = sorted(set(recorded) | set(lineage))
        changed = [key for key in changed if recorded.get(key) != lineage.get(key)]
        raise ValueError(f"lineage mismatch for keys: {changed}")
    return json.loads((directory / "status.json").read_text())


def complete_record(directory: Path, result: dict) -> None:
    _write_json_atomic(directory / "result.json", result)
    _write_json_atomic(
        directory / "status.json",
        {"state": "completed", "finished_at": datetime.now(timezone.utc).isoformat()},
    )


def fail_record(directory: Path, error: Exception) -> None:
    _write_json_atomic(
        directory / "status.json",
        {
            "state": "failed",
            "finished_at": datetime.now(timezone.utc).isoformat(),
            "error_type": type(error).__name__,
            "error": str(error),
        },
    )
