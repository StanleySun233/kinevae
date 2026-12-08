import argparse
import hashlib
import json
from pathlib import Path

import torch
import yaml

from kine_ablation import ROOT
from kine_initialization import FirstObservedKine
from run_kine_matched import evaluate
from run_literature_baselines import load_split, TensorBatches, PROTOCOL_ROOT
from ais_rvae.contracts import Prediction
from ais_rvae.runtime.devices import GPUMonitor, observe_gpus, select_device_row, verify_cuda_device
from ais_rvae.runtime.trainer import _validate


class MotionControl(FirstObservedKine):
    def __init__(self, raw, scale):
        super().__init__('wo_anchor' if raw else 'wo_pair')
        self.innovation_scale = scale
        self.missing_scale = 1.5 * scale

    def adaptive_state(self, batch):
        state = super().adaptive_state(batch)
        if self.variant != 'wo_anchor':
            return state
        indices = torch.arange(batch.history_length, device=batch.observations.device)
        last = torch.where(batch.observation_mask[..., :2], indices[None, :, None], -1).amax(dim=1)
        observed_times = batch.context_times.gather(1, last.clamp_min(0))
        elapsed = (batch.context_times[:, -1, None] - observed_times).to(state.dtype)
        position = state[:, :2] + elapsed * state[:, 2:]
        return torch.cat((torch.where(last >= 0, position, state[:, :2]), state[:, 2:]), dim=-1)

    def forward(self, batch, samples=128):
        _, base = self._base(batch)
        means = base[:, None]
        draws = means + 10 * torch.randn(batch.batch_size, samples, batch.horizon, 2,
                                       device=base.device, dtype=base.dtype)
        return Prediction(means, draws, likelihood_scale=torch.full_like(means, 10.0))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--device', type=int, choices=(0, 1), required=True)
    parser.add_argument('--smoke', action='store_true')
    parser.add_argument('--model', choices=('constant_velocity_elapsed', 'adaptive_filter'), required=True)
    args = parser.parse_args()
    torch.set_num_threads(4)
    physical = select_device_row(observe_gpus(), (args.device,))
    device = torch.device(f'cuda:{verify_cuda_device(physical)}')
    count, samples = (128, 8) if args.smoke else (4096, 128)
    root = ROOT / 'research/artifacts/icassp2027_matched'
    cache = torch.load(ROOT / 'data/processed/windows_60x30_v1.pt', mmap=True, weights_only=False)
    log = lambda phase, **values: print(json.dumps({'phase': phase, **values}), flush=True)
    validation = load_split(cache, 1, count, device, log)
    test = load_split(cache, 2, count, device, log)
    pilot = yaml.safe_load((PROTOCOL_ROOT / 'research/manifests/pilot_v1.yaml').read_text())
    for name, raw in ((args.model, args.model == 'constant_velocity_elapsed'),):
        output = root / (name + ('_smoke' if args.smoke else ''))
        output.mkdir(parents=True, exist_ok=False)
        with GPUMonitor(output / 'gpu.csv', physical):
            candidates = []
            for scale in ((30.0,) if raw else (10.0, 30.0, 100.0)):
                model = MotionControl(raw, scale).to(device).eval()
                torch.manual_seed(20260916)
                energy, ade = _validate(model, TensorBatches(validation), device, samples, None)
                candidates.append({'scale': scale, 'energy': energy, 'ade': ade})
            selected = min(candidates, key=lambda item: item['energy'])
            model = MotionControl(raw, selected['scale']).to(device).eval()
            results = evaluate(model, test, samples, output, pilot, log)
            lineage = {'validation_candidates': candidates, 'selected': selected, 'device': physical,
                       'predictive_samples': samples, 'validation_windows': count, 'test_windows': count,
                       'training_steps': 0, 'report_scale_m': 10.0,
                       'source_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
            (output / 'summary.json').write_text(json.dumps({'status': 'completed', 'lineage': lineage, 'results': results}, indent=2))
            (output / 'status.json').write_text(json.dumps({'status': 'completed'}))
            log('completed', model=name)


if __name__ == '__main__':
    main()
