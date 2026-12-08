from __future__ import annotations

import subprocess


def current_code_commit() -> str:
    return subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
