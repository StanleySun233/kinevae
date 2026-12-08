from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from ais_rvae.evaluation.bootstrap import paired_cluster_bootstrap, paired_cluster_bootstrap_macro_distribution

BOOTSTRAP_REPLICATES = 10000
BOOTSTRAP_SEED = 20260917


def _summary(root: Path, suite: str, model: str, identity: str | None) -> dict:
    base = root / suite / model / "17"
    path = base / "nonlearned" / "summary.json" if identity is None else base / identity / "summary.json"
    if not path.is_file():
        raise ValueError(f"missing summary: {path}")
    return json.loads(path.read_text())


def _prediction(summary_path: Path, condition: str) -> dict[str, torch.Tensor]:
    return torch.load(summary_path.parent / condition / "predictions.pt", weights_only=True)


def _interval(first: torch.Tensor, second: torch.Tensor, clusters: torch.Tensor) -> dict:
    interval = paired_cluster_bootstrap(
        first,
        second,
        clusters,
        replicates=BOOTSTRAP_REPLICATES,
        seed=BOOTSTRAP_SEED,
    )
    return {"estimate": interval.estimate, "lower": interval.lower, "upper": interval.upper, "confidence": interval.confidence, "replicates": interval.replicates}


def _distribution_interval(distribution: torch.Tensor, estimate: float) -> dict:
    tail = 0.025
    return {
        "estimate": estimate,
        "lower": float(torch.quantile(distribution, tail)),
        "upper": float(torch.quantile(distribution, 1 - tail)),
        "confidence": 0.95,
        "replicates": BOOTSTRAP_REPLICATES,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--candidate-root", type=Path)
    parser.add_argument("--control-root", type=Path)
    parser.add_argument("--suite", required=True)
    parser.add_argument("--candidate", required=True)
    parser.add_argument("--candidate-identity", required=True)
    parser.add_argument("--control", required=True)
    parser.add_argument("--control-identity")
    parser.add_argument("--candidate-evaluation-id")
    parser.add_argument("--control-evaluation-id")
    parser.add_argument("--evaluation-id", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    candidate_root = (args.candidate_root or args.root) / "evaluation" / (args.candidate_evaluation_id or args.evaluation_id)
    control_root = (args.control_root or args.root) / "evaluation" / (args.control_evaluation_id or args.evaluation_id)
    control_identity = args.control_identity
    candidate = _summary(candidate_root, args.suite, args.candidate, args.candidate_identity)
    control = _summary(control_root, args.suite, args.control, control_identity)
    candidate_path = candidate_root / args.suite / args.candidate / "17" / args.candidate_identity / "summary.json"
    control_path = control_root / args.suite / args.control / "17" / (control_identity or "nonlearned") / "summary.json"
    conditions = []
    aggregate_inputs = {key: {"first": [], "second": [], "clusters": []} for key in ("ADE", "FDE", "EnergyScore", "NLL")}
    for index, name in enumerate(candidate["conditions"]):
        left = candidate["conditions"][name]
        right = control["conditions"].get(name)
        if right is None or left.get("status") != "completed" or right.get("status") != "completed":
            continue
        left_scores = _prediction(candidate_path, name)
        right_scores = _prediction(control_path, name)
        if not torch.equal(left_scores["example_ids"], right_scores["example_ids"]):
            raise ValueError(f"example id mismatch: {name}")
        if not torch.equal(left_scores["cluster_indices"], right_scores["cluster_indices"]):
            raise ValueError(f"cluster mismatch: {name}")
        item = {"condition": name, "count": int(left["count"]), "metrics": {}}
        for metric in aggregate_inputs:
            item["metrics"][metric] = _interval(left_scores["scores"][metric], right_scores["scores"][metric], left_scores["cluster_indices"])
            aggregate_inputs[metric]["first"].append(left_scores["scores"][metric])
            aggregate_inputs[metric]["second"].append(right_scores["scores"][metric])
            aggregate_inputs[metric]["clusters"].append(left_scores["cluster_indices"])
        conditions.append(item)
    aggregate = {}
    for metric in aggregate_inputs:
        inputs = aggregate_inputs[metric]
        distribution = paired_cluster_bootstrap_macro_distribution(
            inputs["first"],
            inputs["second"],
            inputs["clusters"],
            replicates=BOOTSTRAP_REPLICATES,
            seed=BOOTSTRAP_SEED,
        )
        estimate = float(torch.stack([torch.tensor(item["metrics"][metric]["estimate"]) for item in conditions]).mean())
        aggregate[metric] = _distribution_interval(distribution, estimate)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps({"suite": args.suite, "candidate": args.candidate, "control": args.control, "candidate_evaluation_id": args.candidate_evaluation_id or args.evaluation_id, "control_evaluation_id": args.control_evaluation_id or args.evaluation_id, "bootstrap_replicates": BOOTSTRAP_REPLICATES, "bootstrap_seed": BOOTSTRAP_SEED, "cluster_unit": "shared_trajectory_cluster_indices", "aggregate_unit": "condition_macro_shared_cluster_resampling", "conditions": conditions, "aggregate": aggregate}, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
