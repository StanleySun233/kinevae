import argparse
import hashlib
import json
import math
import time
from dataclasses import replace
from datetime import datetime, timedelta, timezone
from pathlib import Path

import torch
import yaml
from torch import nn
from torch.distributions import kl_divergence
from torch.nn import functional as F

from util.batches import TensorBatches, load_split
from util.evaluation.baseline import evaluate
from util.experiment_data import DATA, ROOT
from model.baselines.external import KalmanGRUMode, MultipleVariationalKalmanGRU
from model.baselines.matched import ModelConfig
from util.runtime.trainer import _validate


class LengthUnitLinear(nn.Module):
    def __init__(self, linear, scale):
        super().__init__()
        self.linear = linear
        self.scale = scale

    def forward(self, x):
        return self.linear(x) / self.scale


class LengthUnitMotion(nn.Module):
    def __init__(self, motion, scale):
        super().__init__()
        self.core = motion
        self.scale = scale
        self.core.velocity_increment = LengthUnitLinear(self.core.velocity_increment, scale)

    def prior(self, representation):
        return self.core.prior(representation)

    def recognition(self, representation, targets, mask):
        return self.core.recognition(representation, targets, mask)

    def decode(self, state, latent, representation, offsets):
        return self.core.decode(state, latent, representation, offsets)

    def likelihood_scale(self):
        return self.core.likelihood_scale() / self.scale


class MaskedMode(KalmanGRUMode):
    def __init__(self, config, scale):
        super().__init__(config)
        self.coordinate_scale = scale
        self.motion = LengthUnitMotion(self.motion, scale)

    def _representation(self, batch):
        masked = torch.where(batch.observation_mask, batch.observations, torch.zeros_like(batch.observations))
        features = torch.cat((masked, batch.observation_mask.to(masked.dtype)), dim=-1)
        _, hidden = self.encoder(features)
        state = masked[:, 0]
        variance = torch.full_like(state, 1 / self.coordinate_scale**2)
        process = (F.softplus(self.log_process_scale) + 1e-3) / self.coordinate_scale
        measurement = (F.softplus(self.log_measurement_scale) + 1e-3) / self.coordinate_scale
        transition = self.transition
        transition_var = transition.square().T
        for step in range(1, batch.history_length):
            predicted = state @ transition.T
            prior_var = variance @ transition_var + process.square()
            gain = prior_var / (prior_var + measurement.square())
            gain = gain * batch.observation_mask[:, step]
            state = predicted + gain * (masked[:, step] - predicted)
            variance = (1 - gain) * prior_var
        return hidden[-1], state


class AISKalmanGRU(MultipleVariationalKalmanGRU):
    def __init__(self, coordinate_scale=1000.0):
        nn.Module.__init__(self)
        config = ModelConfig()
        self.models = nn.ModuleList(MaskedMode(config, coordinate_scale) for _ in range(3))
        self.mode_head = nn.Linear(config.history_dim, len(self.models))
        self.modes = len(self.models)
        self.coordinate_scale = coordinate_scale

    def normalized(self, batch):
        return replace(batch, observations=batch.observations / self.coordinate_scale,
                       targets=batch.targets / self.coordinate_scale)

    def forward(self, batch, samples=128):
        prediction = super().forward(self.normalized(batch), samples)
        return replace(prediction, component_means=prediction.component_means * self.coordinate_scale,
                       samples=prediction.samples * self.coordinate_scale,
                       likelihood_scale=prediction.likelihood_scale * self.coordinate_scale)

    def loss(self, batch):
        batch = self.normalized(batch)
        weights = self._mode_weights(batch)
        losses = []
        for mode in self.models:
            h, state = mode._representation(batch)
            prior = mode.motion.prior(h)
            posterior = mode.motion.recognition(h, batch.targets, batch.target_mask)
            mean = mode.motion.decode(state[:, None], posterior.rsample()[:, None], h,
                                      mode._query_offsets(batch))[:, 0]
            scale = mode.motion.likelihood_scale()
            target = torch.where(batch.target_mask[..., None], batch.targets, mean.detach())
            nll = (0.5 * ((target - mean) / scale).square() + scale.log() + 0.5 * math.log(2 * math.pi)).sum(-1)
            nll = torch.where(batch.target_mask, nll, 0).sum(-1) / batch.target_mask.sum(-1).clamp_min(1)
            losses.append(nll + 0.1 * kl_divergence(posterior, prior).sum(-1))
        loss = (weights * torch.stack(losses, dim=-1)).sum(-1).mean()
        return {"total": loss}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--memory-fraction", type=float)
    args = parser.parse_args()
    torch.set_num_threads(4)
    started = time.monotonic()
    log = lambda phase, **kw: print(json.dumps({"phase": phase, "elapsed": time.monotonic() - started, **kw}), flush=True)
    args.output.mkdir(parents=True, exist_ok=False)
    torch.manual_seed(17)
    device = torch.device(args.device)
    if args.memory_fraction is not None:
        torch.cuda.set_per_process_memory_fraction(args.memory_fraction, device)
    log("device", torch=torch.__version__, name=str(device))
    counts = (1024, 128, 128) if args.smoke else (100000, 4096, 4096)
    splits = {
        name: load_split(DATA, split, counts[split], device, log, augment=split == 0)
        for split, name in enumerate(("train", "validation", "test"))
    }
    model = AISKalmanGRU().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
    steps, samples = (20, 8) if args.smoke else (10000, 128)
    best = float("inf")
    best_step = 0
    step = 0
    train_started = time.monotonic()
    while step < steps:
        model.train()
        for batch in TensorBatches(splits["train"], shuffle=True):
            optimizer.zero_grad(set_to_none=True)
            loss = model.loss(batch)["total"]
            loss.backward()
            optimizer.step()
            step += 1
            if step % 100 == 0 or step == steps:
                seconds = time.monotonic() - train_started
                remain = seconds * (steps - step) / step
                log("training", step=step, total_steps=steps, loss=float(loss.detach()),
                    seconds_remaining=round(remain), eta_utc=(datetime.now(timezone.utc) + timedelta(seconds=remain)).isoformat())
            if step == steps:
                break
        energy, ade = _validate(model, TensorBatches(splits["validation"]), device, samples, 16)
        if energy < best:
            best, best_step = energy, step
            torch.save(model.state_dict(), args.output / "best.pt")
        log("validation", step=step, ES=energy, ADE=ade, best_step=best_step)
    model.load_state_dict(torch.load(args.output / "best.pt", map_location=device, weights_only=True))
    pilot = yaml.safe_load((ROOT / "util/config/pilot_v1.yaml").read_text())
    results = evaluate(model, splits["test"], samples, args.output, pilot, log)
    macro = {name: {key: sum(r["metrics"][key] for r in cases.values() if r["status"] == "completed") /
                    sum(r["status"] == "completed" for r in cases.values())
                    for key in ("ADE", "FDE", "EnergyScore", "NLL")} for name, cases in results.items()}
    summary = {"status": "completed", "model": "MKGRU-style AIS protocol adaptation with physical-unit initialization", "smoke": args.smoke,
               "training_steps": steps, "training_seed": 17, "samples": samples, "best_step": best_step,
               "validation_energy": best, "results": results, "macro": macro,
               "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2))
    log("completed", macro=macro)


if __name__ == "__main__":
    main()
