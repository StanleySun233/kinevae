import argparse
import hashlib
import json
import subprocess
import time
from pathlib import Path

import torch
import yaml

from model.baselines.literature_models import build_literature_model
from util.batches import TensorBatches, load_split
from util.evaluation.baseline import evaluate
from util.experiment_data import DATA, ROOT
from util.experiment_device import monitor_device, select_device
from util.runtime.trainer import _validate


def main():
    parser = argparse.ArgumentParser()
    configs = json.loads((ROOT / "util/config/baselines.json").read_text())
    parser.add_argument("--model", required=True, choices=configs)
    parser.add_argument("--device", default="0")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--validation-only", action="store_true")
    parser.add_argument("--checkpoint", type=Path)
    args = parser.parse_args()
    settings = configs[args.model]
    torch.set_num_threads(4)
    device, selected = select_device(args.device)
    run_name = args.model + ("_smoke" if args.smoke else "")
    output = args.output or ROOT / "runs" / "comparisons" / run_name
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

    sources = [Path(__file__), ROOT / "model/baselines/literature_models.py", ROOT / "util/evaluation/runner.py", ROOT / "util/data/corruptions.py"]
    sources += list((ROOT / "model/vendor").rglob("*.py")) + list((ROOT / "model/baselines").glob("*_adapter.py"))
    if args.model in ('gru_cvae', 'student_t'):
        sources += [ROOT / 'model/baselines/matched.py',
                    ROOT / 'model/motion_cvae.py']
    lineage = {"model": args.model, "code_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(), "source_hashes": {str(p.relative_to(ROOT)): digest(p) for p in sources}, "torch": torch.__version__, "device": selected, "training_steps": 20 if args.smoke else 10000, "learning_rate": settings["learning_rate"], "validation_only": args.validation_only, "predictive_samples": 8 if args.smoke else 128, "training_seed": 17, "model_manifest": "util/config/baselines.json"}
    (output / "lineage.json").write_text(json.dumps(lineage, indent=2))
    lineage["gradient_clip"] = settings["gradient_clip"]
    (output / "status.json").write_text(json.dumps({"status": "running"}))
    with monitor_device(output / "gpu.csv", selected):
        try:
            cache = DATA
            train = load_split(cache, 0, 1024 if args.smoke else 100000, device, log, augment=True)
            validation = load_split(cache, 1, 128 if args.smoke else 4096, device, log)
            log("tensor_ready", train_rows=train.batch_size, validation_rows=validation.batch_size)
            torch.manual_seed(17)
            model = build_literature_model(args.model).to(device)
            if args.model == 'seneva':
                model.training_budget = lineage['training_steps']
            model.coordinate_scale = settings["coordinate_scale"]
            lineage["normalization_m"] = model.coordinate_scale
            (output / "lineage.json").write_text(json.dumps(lineage, indent=2))
            optimizer = torch.optim.AdamW(model.parameters(), lr=settings["learning_rate"], weight_decay=1e-4)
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
                    if settings["gradient_clip"] > 0:
                        torch.nn.utils.clip_grad_norm_(model.parameters(), settings["gradient_clip"])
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
                pilot = yaml.safe_load((ROOT / "util/config/pilot_v1.yaml").read_text())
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
