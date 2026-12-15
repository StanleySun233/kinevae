from contextlib import nullcontext

import torch

from ais_rvae.runtime.devices import GPUMonitor, observe_gpus, select_device_row, verify_cuda_device


def select_device(requested):
    if requested == "cpu":
        return torch.device("cpu"), {"device": "cpu"}
    physical = select_device_row(observe_gpus(), (int(requested),))
    return torch.device(f"cuda:{verify_cuda_device(physical)}"), physical


def monitor_device(path, physical):
    if physical.get("device") == "cpu":
        return nullcontext()
    return GPUMonitor(path, physical)
