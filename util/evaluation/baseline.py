import json
from dataclasses import replace

import torch

from util.batches import TensorBatches
from util.evaluation.conditions import apply_condition, corruption_conditions, natural_regime_mask, select_batch
from util.evaluation.runner import prediction_scores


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
