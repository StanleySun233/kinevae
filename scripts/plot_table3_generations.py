from pathlib import Path
import sys

import matplotlib.pyplot as plt
import torch


ROOT = Path(__file__).resolve().parents[1]
PROTOCOL_ROOT = ROOT / ".worktrees" / "ais-rvae-v3"
sys.path.insert(0, str(PROTOCOL_ROOT / "src"))

from ais_rvae.baselines.matched import ModelConfig, build_model
from ais_rvae.data.dataset import WindowDataset
from ais_rvae.evaluation.conditions import apply_condition, corruption_conditions
from ais_rvae.runtime.augmentation import quality_pair
from ais_rvae.runtime.runner import collate_model_batch
from ais_rvae.runtime.trainer import _move_batch


MODEL_NAME = "adaptive_residual_masked_hetero_robust_student_t_scale15_regime_calibrated_low015_high11_latenttemp005_high1"
CHECKPOINT = PROTOCOL_ROOT / "research/artifacts/icassp_ais_rvae_v4_candidate_v27_regime_latent_temperature/experiments/candidate_v27_regime_latent_temperature" / MODEL_NAME / "17/best.pt"
OUTPUT = ROOT / "paper/figures/table3_generations.png"
CONDITIONS = (
    ("Clean", None),
    ("Position, 100 m", "position_100m"),
    ("Speed, 4 kn", "sog_4kn"),
    ("Course, 40°", "cog_40deg"),
    ("Random loss, 50%", "random_dropout_0.5"),
    ("Block loss, 50%", "block_dropout_0.5"),
)


def load_test_batch(device: torch.device):
    cache = ROOT / "data/processed/windows_60x30_v1.pt"
    dataset = WindowDataset(cache, split=2)
    generator = torch.Generator().manual_seed(20260920)
    rows = torch.randperm(len(dataset), generator=generator)[:256].tolist()
    batch = collate_model_batch([dataset[index] for index in rows])
    clean, _ = quality_pair(batch, seed=2026001)
    return _move_batch(clean, device)


def representative_index(prediction, batch):
    mean = prediction.predictive_mean()
    error = torch.linalg.vector_norm(mean - batch.targets, dim=-1)
    valid = batch.target_mask
    ade = (error * valid).sum(-1) / valid.sum(-1).clamp_min(1)
    return int(torch.argsort(ade)[ade.numel() // 2])


def decoded_components(prediction, index):
    return prediction.component_means[index, :32].detach().cpu()


def draw_panel(axis, title, batch, prediction, index, label):
    history = batch.observations[index, :, :2].detach().cpu()
    target = batch.targets[index].detach().cpu()
    generated = decoded_components(prediction, index)
    axis.plot(history[:, 0], history[:, 1], color="#4a5568", linewidth=1.2, label="history" if label else None)
    axis.scatter(history[-1, 0], history[-1, 1], s=12, color="#4a5568", zorder=3)
    for path in generated:
        axis.plot(path[:, 0], path[:, 1], color="#3b82f6", alpha=0.13, linewidth=0.55)
    axis.plot(target[:, 0], target[:, 1], color="#dc2626", linewidth=1.25, label="target" if label else None)
    axis.set_title(f"{label} {title}", fontsize=7.5, loc="left", pad=2)
    axis.set_aspect("equal", adjustable="datalim")
    axis.set_xticks([])
    axis.set_yticks([])
    for spine in axis.spines.values():
        spine.set_linewidth(0.35)
        spine.set_color("#94a3b8")


def main():
    torch.manual_seed(20260916)
    device = torch.device("cuda:0")
    model = build_model(MODEL_NAME, ModelConfig()).to(device)
    model.load_state_dict(torch.load(CHECKPOINT, map_location=device, weights_only=True))
    model.eval()
    batch = load_test_batch(device)
    pilot = __import__("yaml").safe_load((PROTOCOL_ROOT / "research/manifests/pilot_v1.yaml").read_text())
    unseen = corruption_conditions(pilot["corruptions"], "unseen_test")
    figure, axes = plt.subplots(3, 2, figsize=(3.5, 3.8), constrained_layout=True)
    with torch.no_grad():
        for number, ((title, condition), axis) in enumerate(zip(CONDITIONS, axes.ravel())):
            conditioned = batch if condition is None else apply_condition(batch, unseen[condition], pilot["seeds"]["corruption_test"])
            prediction = model(conditioned, samples=128)
            draw_panel(axis, title, conditioned, prediction, representative_index(prediction, conditioned), chr(ord("a") + number) + ")")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="lower center", ncol=2, fontsize=6.5, frameon=False, bbox_to_anchor=(0.5, -0.02))
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(OUTPUT, dpi=400, bbox_inches="tight", pad_inches=0.02)


if __name__ == "__main__":
    main()
