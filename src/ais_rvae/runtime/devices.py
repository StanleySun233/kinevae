from __future__ import annotations

import csv
import subprocess
import threading
from pathlib import Path


GPU_QUERY = (
    "index,uuid,name,memory.total,memory.used,memory.free,"
    "utilization.gpu,temperature.gpu,power.draw"
)


def observe_gpus() -> list[dict]:
    command = [
        "nvidia-smi",
        f"--query-gpu={GPU_QUERY}",
        "--format=csv,noheader,nounits",
    ]
    completed = subprocess.run(command, check=True, capture_output=True, text=True)
    process_command = [
        "nvidia-smi",
        "--query-compute-apps=gpu_uuid,pid,used_memory,process_name",
        "--format=csv,noheader,nounits",
    ]
    processes = subprocess.run(process_command, check=True, capture_output=True, text=True)
    process_counts: dict[str, int] = {}
    for row in csv.reader(line for line in processes.stdout.splitlines() if line.strip()):
        uuid = row[0].strip()
        process_counts[uuid] = process_counts.get(uuid, 0) + 1
    rows = []
    for values in csv.reader(line for line in completed.stdout.splitlines() if line.strip()):
        values = [value.strip() for value in values]
        rows.append(
            {
                "index": int(values[0]),
                "uuid": values[1],
                "name": values[2],
                "total_mib": float(values[3]),
                "used_mib": float(values[4]),
                "free_mib": float(values[5]),
                "utilization": float(values[6]),
                "temperature_c": float(values[7]),
                "power_w": float(values[8]),
                "active_processes": process_counts.get(values[1], 0),
            }
        )
    return rows


def select_device(
    rows: list[dict],
    approved: tuple[int, ...] = (0, 1),
    maximum_idle_utilization: float = 5.0,
) -> int:
    candidates = [
        row
        for row in rows
        if row["index"] in approved
        and row.get("active_processes", 0) == 0
        and row.get("utilization", 0) <= maximum_idle_utilization
    ]
    if not candidates:
        raise RuntimeError("no approved idle GPU is available")
    return int(max(candidates, key=lambda row: row["free_mib"])["index"])


class GPUMonitor:
    def __init__(self, output_path: Path, interval_seconds: float = 5.0) -> None:
        self.output_path = output_path
        self.interval_seconds = interval_seconds
        self.stop_event = threading.Event()
        self.thread: threading.Thread | None = None

    def _run(self) -> None:
        fieldnames = [
            "index",
            "uuid",
            "name",
            "total_mib",
            "used_mib",
            "free_mib",
            "utilization",
            "temperature_c",
            "power_w",
            "active_processes",
        ]
        self.output_path.parent.mkdir(parents=True, exist_ok=True)
        with self.output_path.open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=fieldnames)
            writer.writeheader()
            while not self.stop_event.is_set():
                writer.writerows(observe_gpus())
                stream.flush()
                self.stop_event.wait(self.interval_seconds)

    def __enter__(self) -> "GPUMonitor":
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        self.stop_event.set()
        if self.thread is not None:
            self.thread.join(timeout=self.interval_seconds + 1)
