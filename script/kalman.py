import argparse
import hashlib
import itertools
import json
from pathlib import Path

import numpy as np
import torch
import yaml

from util.batches import load_split
from util.evaluation.baseline import suites
from util.experiment_data import DATA, ROOT
from util.evaluation.conditions import apply_condition, natural_regime_mask, select_batch
from util.runtime.trainer import _move_batch


def state(batch, position_sigma, velocity_sigma, acceleration_sigma):
    obs = batch.observations.numpy().astype(np.float64)
    mask = batch.observation_mask.numpy()
    times = batch.context_times.numpy().astype(np.int64)
    p = np.zeros((len(obs), 2))
    v = np.zeros_like(p)
    pp = np.full_like(p, 1e8)
    pv = np.zeros_like(p)
    vv = np.full_like(p, 1e4)
    q = acceleration_sigma ** 2
    for t in range(obs.shape[1]):
        if t:
            dt = np.maximum(times[:, t] - times[:, t - 1], 0)[:, None].astype(np.float64)
            p = p + dt * v
            pp = pp + 2 * dt * pv + dt**2 * vv + q * dt**4 / 4
            pv = pv + dt * vv + q * dt**3 / 2
            vv = vv + q * dt**2
        valid = mask[:, t, :2]
        den = pp + position_sigma ** 2
        kp = np.where(valid, pp / den, 0)
        kv = np.where(valid, pv / den, 0)
        innovation = np.where(valid, obs[:, t, :2] - p, 0)
        p, v = p + kp * innovation, v + kv * innovation
        pp, pv, vv = pp - kp * pp, pv - kp * pv, vv - kv * pv
        valid = mask[:, t, 2:]
        den = vv + velocity_sigma ** 2
        kp = np.where(valid, pv / den, 0)
        kv = np.where(valid, vv / den, 0)
        innovation = np.where(valid, obs[:, t, 2:] - v, 0)
        p, v = p + kp * innovation, v + kv * innovation
        pp, pv, vv = pp - kp * pv, pv - kv * pv, vv - kv * vv
    return p, v


def scores(batch, parameters):
    p, v = state(batch, **parameters)
    offsets = batch.query_offsets.numpy()
    if offsets.ndim == 1:
        offsets = offsets[None]
    predicted = p[:, None] + offsets[..., None] * v[:, None]
    valid = batch.target_mask.numpy()
    distance = np.linalg.norm(predicted - batch.targets.numpy(), axis=-1)
    ade = np.where(valid, distance, 0).sum(axis=1) / valid.sum(axis=1)
    last = np.where(valid, np.arange(valid.shape[1])[None], -1).max(axis=1)
    fde = distance[np.arange(len(last)), last]
    return {"ADE": torch.from_numpy(ade).float(), "FDE": torch.from_numpy(fde).float()}


def conditions(data, suite, seed, corruption_device):
    device_data = _move_batch(data, corruption_device)
    for name, (spec, selector) in suite.items():
        batch = data if spec is None else _move_batch(apply_condition(device_data, spec, seed), torch.device("cpu"))
        if selector is not None:
            mask = natural_regime_mask(batch, selector) if isinstance(selector, str) else batch.region_indices == selector
            if not mask.any():
                continue
            batch = select_batch(batch, mask)
        yield name, batch


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--corruption-device", default="cuda:0")
    parser.add_argument("--memory-fraction", type=float)
    args = parser.parse_args()
    torch.set_num_threads(4)
    args.output.mkdir(parents=True, exist_ok=False)
    count = 128 if args.smoke else 4096
    corruption_device = torch.device(args.corruption_device)
    if args.memory_fraction is not None:
        torch.cuda.set_per_process_memory_fraction(args.memory_fraction, corruption_device)
    log = lambda phase, **row: print(json.dumps({"phase": phase, **row}), flush=True)
    cache = DATA
    pilot = yaml.safe_load((ROOT / "util/config/pilot_v1.yaml").read_text())
    plan = suites(pilot)
    process = json.loads((ROOT / "util/config/process_noise_v1.json").read_text())
    base = process["isotropic_scale_m_per_s2"]
    validation = load_split(cache, 1, count, torch.device("cpu"), log)
    grid = itertools.product((10.0, 30.0, 100.0), (0.257222, 0.514444, 1.028889), (base, base * 10, base * 100))
    candidates = [{"position_sigma": p, "velocity_sigma": v, "acceleration_sigma": a} for p, v, a in grid]
    validation_ades = [[] for _ in candidates]
    for name, batch in conditions(validation, plan["common_protocol"], pilot["seeds"]["corruption_validation"], corruption_device):
        for values, params in zip(validation_ades, candidates):
            values.append(float(scores(batch, params)["ADE"].mean()))
        log("validation_condition", condition=name)
    ranking = [{"parameters": params, "validation_macro_ADE": float(np.mean(values))}
               for params, values in zip(candidates, validation_ades)]
    best = min(ranking, key=lambda row: row["validation_macro_ADE"])
    log("selected", **best)
    test = load_split(cache, 2, count, torch.device("cpu"), log)
    results = {}
    for group, suite in plan.items():
        results[group] = {}
        for name, batch in conditions(test, suite, pilot["seeds"]["corruption_test"], corruption_device):
            fs = scores(batch, best["parameters"])
            output = args.output / "predictions" / group / name
            output.mkdir(parents=True)
            torch.save({"scores": fs, "example_ids": batch.example_ids, "cluster_indices": batch.cluster_indices},
                       output / "predictions.pt")
            row = {"status": "completed", "count": batch.batch_size,
                   "metrics": {key: float(value.mean()) for key, value in fs.items()}}
            results[group][name] = row
            log("test_condition", group=group, condition=name, **row)
    macro = {name: {k: float(np.mean([x["metrics"][k] for x in cases.values()]))
                    for k in ("ADE", "FDE")} for name, cases in results.items()}
    summary = {"status": "completed", "smoke": args.smoke, "test_windows": count,
               "corruption_device": str(corruption_device),
               "benchmark": "KineVAE AIS temporal split",
               "validation_rule": "Minimum macro-ADE on the common protocol validation windows",
               "selection": best, "validation_candidates": ranking, "results": results, "macro": macro,
               "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2))
    log("completed", macro=macro)


if __name__ == "__main__":
    main()
