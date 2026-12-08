import argparse
import hashlib
import json
import subprocess
import sys
import time
from dataclasses import fields, replace
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PROTOCOL_ROOT = ROOT / ".worktrees/ais-rvae-v3"
sys.path.insert(0, str(PROTOCOL_ROOT / "src"))

import torch
import yaml

from ais_rvae.contracts import ModelBatch
from ais_rvae.data.dataset import WindowDataset
from ais_rvae.evaluation.conditions import apply_condition, corruption_conditions, natural_regime_mask, select_batch
from ais_rvae.evaluation.runner import prediction_scores
from ais_rvae.runtime.augmentation import quality_pair
from ais_rvae.runtime.devices import GPUMonitor, observe_gpus, select_device_row, verify_cuda_device
from ais_rvae.runtime.runner import collate_model_batch
from ais_rvae.runtime.trainer import _move_batch, _validate
from literature_models import build_literature_model


class TensorBatches:
    def __init__(self, data, batch_size=256, shuffle=False):
        self.data = data
        self.batch_size = batch_size
        self.shuffle = shuffle

    def __iter__(self):
        n = self.data.batch_size
        indices = torch.randperm(n) if self.shuffle else torch.arange(n)
        indices = indices.to(self.data.observations.device)
        for start in range(0, n, self.batch_size):
            yield select_batch(self.data, indices[start:start + self.batch_size])


def merge_batches(batches):
    values = {}
    for field in fields(batches[0]):
        parts = [getattr(batch, field.name) for batch in batches]
        values[field.name] = torch.cat(parts) if torch.is_tensor(parts[0]) else parts[0]
    return ModelBatch(**values)


def load_split(cache, split, count, device, log, augment=False):
    dataset = WindowDataset(cache, split=split)
    generator = torch.Generator().manual_seed(20260918 + split)
    chosen = torch.randperm(len(dataset), generator=generator)[:count].tolist()
    chunks = []
    for start in range(0, len(chosen), 256):
        batch = collate_model_batch([dataset[i] for i in chosen[start:start + 256]])
        if augment:
            batch = quality_pair(batch, seed=2026001)[0]
        chunks.append(batch)
        if start % 8192 == 0:
            log("tensor_preparation", split=split, rows=min(start + 256, len(chosen)), total=len(chosen))
    return _move_batch(merge_batches(chunks), device)


def suites(pilot):
    common = {"clean": (None, None)}
    common.update({name: (spec, None) for name, spec in corruption_conditions(pilot["corruptions"], "train").items()})
    unseen = {name: (spec, None) for name, spec in corruption_conditions(pilot["corruptions"], "unseen_test").items()}
    natural = {name: (None, name) for name in ("observed_gap", "missing_channel", "low_speed", "turning")}
    slices = {"temporal_all": (None, None), **{f"region_{i}": (None, i) for i in range(8)}}
    return {"common_protocol": common, "unseen_corruption": unseen, "natural_regimes": natural, "temporal_region_slices": slices}


@torch.no_grad()
def evaluate(model, data, samples, output, pilot, log):
    model.eval()
    results = {}
    for suite, conditions in suites(pilot).items():
        torch.manual_seed(20260916)
        results[suite] = {}
        for name, (spec, selector) in conditions.items():
            scores, ids, tracks, clusters = {}, [], [], []
            for batch in TensorBatches(data):
                if spec is not None:
                    batch = apply_condition(batch, spec, pilot["seeds"]["corruption_test"])
                if selector is not None:
                    mask = natural_regime_mask(batch, selector) if isinstance(selector, str) else batch.region_indices == selector
                    if not mask.any():
                        continue
                    batch = select_batch(batch, mask)
                prediction = model(batch, samples=samples)
                density_available = prediction.likelihood_scale is not None
                scoring_prediction = prediction if density_available else replace(prediction, likelihood_scale=prediction.samples.new_ones(batch.horizon, 2))
                row = prediction_scores(scoring_prediction, batch.targets, batch.target_mask)
                if not density_available:
                    row.pop("NLL")
                for metric, value in row.items():
                    scores.setdefault(metric, []).append(value.cpu())
                ids.append(batch.example_ids.cpu())
                tracks.append(batch.track_indices.cpu())
                clusters.append(batch.cluster_indices.cpu())
            if not ids:
                results[suite][name] = {"status": "unsupported_empty_slice", "count": 0}
                continue
            combined = {key: torch.cat(value) for key, value in scores.items()}
            path = output / "predictions" / suite / name
            path.mkdir(parents=True, exist_ok=True)
            torch.save({"scores": combined, "example_ids": torch.cat(ids), "track_indices": torch.cat(tracks), "cluster_indices": torch.cat(clusters)}, path / "predictions.pt")
            metrics = {key: float(value.mean()) for key, value in combined.items()}
            results[suite][name] = {"status": "completed", "count": sum(x.numel() for x in ids), "metrics": metrics}
            log("evaluation", suite=suite, condition=name, metrics=metrics)
            (output / "evaluation.json").write_text(json.dumps(results, indent=2))
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--device", type=int, choices=(0, 1), required=True)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--tag", default="")
    parser.add_argument("--coordinate-scale", type=float)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--gradient-clip", type=float, default=0.0)
    parser.add_argument("--validation-only", action="store_true")
    parser.add_argument("--checkpoint", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(4)
    selected = select_device_row(observe_gpus(), (args.device,))
    device = torch.device(f"cuda:{verify_cuda_device(selected)}")
    run_name = args.model + ("_" + args.tag if args.tag else "") + ("_smoke" if args.smoke else "")
    output = ROOT / "research/artifacts/literature_expansion_20260918" / run_name
    output.mkdir(parents=True, exist_ok=False)
    start_time = time.time()

    def log(phase, **values):
        entry = {"elapsed_s": round(time.time() - start_time, 2), "phase": phase, **values}
        message = json.dumps(entry)
        with (output / "run.log").open("a") as stream:
            stream.write(message + "\n")
        print(message, flush=True)

    def digest(path):
        return hashlib.sha256(path.read_bytes()).hexdigest()

    sources = [Path(__file__), ROOT / "scripts/literature_models.py", PROTOCOL_ROOT / "src/ais_rvae/evaluation/runner.py", PROTOCOL_ROOT / "src/ais_rvae/data/corruptions.py"]
    sources += list((ROOT / "research/vendor").rglob("*.py")) + list((ROOT / "scripts").glob("*_adapter.py"))
    if args.model in ('gru_cvae', 'student_t'):
        sources += [PROTOCOL_ROOT / 'src/ais_rvae/baselines/matched.py',
                    PROTOCOL_ROOT / 'src/ais_rvae/models/motion_cvae.py']
    lineage = {"model": args.model, "code_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(), "source_hashes": {str(p.relative_to(ROOT)): digest(p) for p in sources}, "torch": torch.__version__, "device": selected, "training_steps": 20 if args.smoke else args.steps, "learning_rate": args.learning_rate, "validation_only": args.validation_only, "predictive_samples": 8 if args.smoke else 128, "training_seed": 17, "model_manifest": str(ROOT / "research/manifests" / f"{args.model}_ais.json")}
    (output / "lineage.json").write_text(json.dumps(lineage, indent=2))
    lineage["gradient_clip"] = args.gradient_clip
    (output / "status.json").write_text(json.dumps({"status": "running"}))
    with GPUMonitor(output / "gpu.csv", selected):
        try:
            cache = torch.load(ROOT / "data/processed/windows_60x30_v1.pt", mmap=True, weights_only=False)
            train = load_split(cache, 0, 1024 if args.smoke else 100000, device, log, augment=True)
            validation = load_split(cache, 1, 128 if args.smoke else 4096, device, log)
            log("tensor_ready", train_rows=train.batch_size, validation_rows=validation.batch_size)
            torch.manual_seed(17)
            model = build_literature_model(args.model).to(device)
            if args.model == 'seneva':
                model.training_budget = lineage['training_steps']
            if args.coordinate_scale is not None:
                model.coordinate_scale = args.coordinate_scale
            lineage["normalization_m"] = model.coordinate_scale
            (output / "lineage.json").write_text(json.dumps(lineage, indent=2))
            optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=1e-4)
            best_energy = float("inf")
            if args.checkpoint is not None:
                parent = json.loads((args.checkpoint.parent / "summary.json").read_text())
                model.coordinate_scale = parent["lineage"]["normalization_m"]
                state = torch.load(args.checkpoint, weights_only=True, map_location=device)
                model.load_state_dict(state)
                torch.save(state, output / "best.pt")
                best_energy = parent["validation_energy"]
                lineage.update(checkpoint_source=str(args.checkpoint), training_steps=0, source_training_steps=parent["lineage"]["training_steps"], normalization_m=model.coordinate_scale)
                (output / "lineage.json").write_text(json.dumps(lineage, indent=2))
            steps = 0
            for epoch in range(0 if args.checkpoint is not None else 100):
                model.train()
                for batch in TensorBatches(train, shuffle=True):
                    optimizer.zero_grad(set_to_none=True)
                    loss = model.loss(batch)["total"]
                    if not torch.isfinite(loss):
                        raise FloatingPointError(f"nonfinite loss at {steps}")
                    loss.backward()
                    if args.gradient_clip > 0:
                        torch.nn.utils.clip_grad_norm_(model.parameters(), args.gradient_clip)
                    optimizer.step()
                    steps += 1
                    if steps % 20 == 0:
                        log("training", step=steps, loss=float(loss.detach()))
                    if steps >= lineage["training_steps"]:
                        break
                energy, ade = _validate(model, TensorBatches(validation), device, lineage["predictive_samples"], 16)
                improved = energy < best_energy
                if improved:
                    best_energy = energy
                    torch.save(model.state_dict(), output / "best.pt")
                log("validation", step=steps, energy_score=energy, ade=ade, saved=improved)
                if steps >= lineage["training_steps"]:
                    break
            model.load_state_dict(torch.load(output / "best.pt", weights_only=True, map_location=device))
            results = {}
            if not args.validation_only:
                test = load_split(cache, 2, 128 if args.smoke else 4096, device, log)
                pilot = yaml.safe_load((PROTOCOL_ROOT / "research/manifests/pilot_v1.yaml").read_text())
                results = evaluate(model, test, lineage["predictive_samples"], output, pilot, log)
            summary = {"status": "completed", "lineage": lineage, "validation_energy": best_energy, "results": results}
            (output / "summary.json").write_text(json.dumps(summary, indent=2))
            (output / "status.json").write_text(json.dumps({"status": "completed"}))
            log("completed")
        except Exception as error:
            (output / "status.json").write_text(json.dumps({"status": "failed", "error": repr(error)}))
            log("failed", error=repr(error))
            raise


if __name__ == "__main__":
    main()
