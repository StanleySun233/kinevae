from __future__ import annotations

import subprocess
from pathlib import Path


def current_code_commit(repository_root: Path | None = None) -> str:
    return subprocess.check_output(
        ["git", "rev-parse", "HEAD"], text=True, cwd=repository_root
    ).strip()
