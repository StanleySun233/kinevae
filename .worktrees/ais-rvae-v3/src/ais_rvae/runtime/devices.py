from __future__ import annotations

import csv
import os
import subprocess
import threading
from pathlib import Path

import torch


GPU_QUERY = (
    "index,uuid,name,memory.total,memory.used,memory.free,"
    "utilization.gpu,temperature.gpu,power.draw"
)
GPU_QUERY_TIMEOUT_SECONDS = 10


def observe_gpus() -> list[dict]:
    command = [
        "nvidia-smi",
        f"--query-gpu={GPU_QUERY}",
        "--format=csv,noheader,nounits",
    ]
    completed = subprocess.run(
        command,
        check=True,
        capture_output=True,
        text=True,
        timeout=GPU_QUERY_TIMEOUT_SECONDS,
    )
    process_command = [
        "nvidia-smi",
        "--query-compute-apps=gpu_uuid,pid,used_memory,process_name",
        "--format=csv,noheader,nounits",
    ]
    processes = subprocess.run(
        process_command,
        check=True,
        capture_output=True,
        text=True,
        timeout=GPU_QUERY_TIMEOUT_SECONDS,
    )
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
    return int(select_device_row(rows, approved, maximum_idle_utilization)["index"])


def select_device_row(
    rows: list[dict],
    approved: tuple[int, ...] = (0, 1),
    maximum_idle_utilization: float = 5.0,
) -> dict:
    candidates = [
        row
        for row in rows
        if row["index"] in approved
        and row.get("active_processes", 0) == 0
        and row.get("utilization", 0) <= maximum_idle_utilization
    ]
    if not candidates:
        raise RuntimeError("no approved idle GPU is available")
    return max(candidates, key=lambda row: row["free_mib"])


def cuda_ordinal_for_physical(physical_index: int) -> int:
    if "CUDA_VISIBLE_DEVICES" in os.environ:
        raise RuntimeError("CUDA_VISIBLE_DEVICES prevents physical GPU identity verification")
    return physical_index


def _normalized_uuid(value: object) -> str:
    return str(value).lower().removeprefix("gpu-")


def verify_cuda_device(selected_gpu: dict) -> int:
    ordinal = cuda_ordinal_for_physical(selected_gpu["index"])
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available")
    if ordinal >= torch.cuda.device_count():
        raise RuntimeError(f"CUDA ordinal is unavailable: {ordinal}")
    actual = _normalized_uuid(torch.cuda.get_device_properties(ordinal).uuid)
    expected = _normalized_uuid(selected_gpu["uuid"])
    if actual != expected:
        raise RuntimeError(f"CUDA UUID does not match selected physical GPU: {ordinal}")
    return ordinal


class GPUMonitor:
    def __init__(
        self,
        output_path: Path,
        selected_gpu: dict | None = None,
        interval_seconds: float = 5.0,
        initial_timeout_seconds: float = 1.0,
    ) -> None:
        self.output_path = output_path
        self.selected_gpu = selected_gpu
        self.interval_seconds = interval_seconds
        self.initial_timeout_seconds = initial_timeout_seconds
        self.stop_event = threading.Event()
        self.thread: threading.Thread | None = None
        self.error: Exception | None = None
        self.selected_samples = 0
        self.ready_event = threading.Event()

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
        try:
            self.output_path.parent.mkdir(parents=True, exist_ok=True)
            with self.output_path.open("w", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=fieldnames)
                writer.writeheader()
                while not self.stop_event.is_set():
                    rows = observe_gpus()
                    writer.writerows(rows)
                    stream.flush()
                    selected = self.selected_gpu is None or any(
                        row["index"] == self.selected_gpu["index"]
                        and row["uuid"] == self.selected_gpu["uuid"]
                        for row in rows
                    )
                    if selected and self.selected_gpu is not None:
                        self.selected_samples += 1
                    if selected:
                        self.ready_event.set()
                    self.stop_event.wait(self.interval_seconds)
        except Exception as error:
            self.error = error
            self.ready_event.set()
            self.stop_event.set()

    def __enter__(self) -> "GPUMonitor":
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()
        if not self.ready_event.wait(self.initial_timeout_seconds):
            self.stop_event.set()
            self.thread.join(timeout=GPU_QUERY_TIMEOUT_SECONDS + self.interval_seconds + 1)
            if self.thread.is_alive():
                raise RuntimeError("GPU telemetry worker did not stop after initial timeout")
            raise RuntimeError("GPU telemetry did not produce an initial sample")
        if self.error is not None:
            raise RuntimeError(f"GPU telemetry failed: {self.error}") from self.error
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        self.stop_event.set()
        if self.thread is not None:
            self.thread.join(timeout=GPU_QUERY_TIMEOUT_SECONDS + self.interval_seconds + 1)
            if self.thread.is_alive():
                return
        if exc_type is None and self.error is not None:
            raise RuntimeError(f"GPU telemetry failed: {self.error}") from self.error
        if exc_type is None and self.selected_gpu is not None and self.selected_samples == 0:
            raise RuntimeError("GPU telemetry did not observe selected physical device")
