import hashlib
import json
from dataclasses import asdict
from pathlib import Path

from kine_ablation import ROOT
from kine_channel_state import ChannelStateKine
from run_literature_baselines import load_split, TensorBatches
from ais_rvae.evaluation.conditions import natural_regime_mask, select_batch
from ais_rvae.evaluation.bootstrap import paired_cluster_bootstrap
import torch


def main():
    torch.set_num_threads(4)
    root = ROOT / 'research/artifacts/kine_component_ablation'
    output = root / 'channel_low_speed_spread.json'
    assert not output.exists()
    cache = torch.load(ROOT / 'data/processed/windows_60x30_v1.pt', mmap=True, weights_only=False)
    data = load_split(cache, 2, 4096, torch.device('cpu'), lambda *args, **kwargs: None)
    data = select_batch(data, natural_regime_mask(data, 'low_speed'))
    results, scores = {}, {}
    for variant, directory in [('wo_pair', 'channel_state'), ('wo_latent', 'channel_state_wo_latent')]:
        checkpoint = root / directory / 'best.pt'
        model = ChannelStateKine(variant).eval()
        model.load_state_dict(torch.load(checkpoint, map_location='cpu', weights_only=True))
        stored = torch.load(root / directory / 'predictions/natural_regimes/low_speed/predictions.pt',
                            map_location='cpu', weights_only=True)
        assert torch.equal(torch.sort(stored['example_ids']).values, torch.sort(data.example_ids).values)
        torch.manual_seed(20260916)
        between, within, total = [], [], []
        with torch.no_grad():
            for batch in TensorBatches(data):
                prediction = model(batch, samples=128)
                variance_between = prediction.component_means.var(dim=1, unbiased=False).sum(-1)
                df = model.student_t_df
                variance_within = (prediction.likelihood_scale.square() * df / (df-2)).mean(1).sum(-1)
                mask = batch.target_mask
                average = lambda value: (value * mask).sum(-1) / mask.sum(-1)
                between.append(average(variance_between))
                within.append(average(variance_within))
                total.append(average(variance_between + variance_within))
        values = {'between_variance_m2': torch.cat(between),
                  'within_variance_m2': torch.cat(within),
                  'total_variance_m2': torch.cat(total),
                  'rms_radius_m': torch.cat(total).sqrt()}
        scores[directory] = values
        results[directory] = {'checkpoint_sha256': hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
                              **{key: float(value.mean()) for key, value in values.items()}}
    intervals = {key: asdict(paired_cluster_bootstrap(scores['channel_state'][key],
                                                     scores['channel_state_wo_latent'][key],
                                                     data.cluster_indices))
                 for key in scores['channel_state']}
    result = {'status': 'completed', 'split': 'test', 'regime': 'low_speed',
              'windows': data.batch_size, 'clusters': int(data.cluster_indices.unique().numel()),
              'samples': 128, 'difference': 'full minus latent removal',
              'definition': 'per-window horizon-average trace of finite-mixture covariance; RMS radius is its square root',
              'sources': {name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest()
                          for name in ['scripts/diagnose_kine_spread.py', 'scripts/kine_channel_state.py',
                                       'scripts/kine_availability.py', 'scripts/kine_centered_training.py']},
              'results': results, 'intervals': intervals}
    output.write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
