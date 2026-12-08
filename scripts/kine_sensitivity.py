import argparse
import hashlib
import json
import time
from pathlib import Path

from kine_ablation import ROOT, KineAblation
from kine_channel_state import ChannelStateKine
from run_literature_baselines import load_split, TensorBatches, PROTOCOL_ROOT
from ais_rvae.evaluation.conditions import apply_condition, corruption_conditions
from ais_rvae.evaluation.runner import prediction_scores
import torch
import yaml


SETTINGS = {
    'reference': {},
    'latent_low_0025': {'latent_temperature_low_factor': 0.025},
    'latent_low_010': {'latent_temperature_low_factor': 0.10},
    'latent_threshold_000': {'latent_temperature_threshold': 0.0},
    'latent_threshold_020': {'latent_temperature_threshold': 0.2},
    'state_and_statistic_scale_15': {'innovation_scale': 15.0, 'missing_scale': 22.5},
    'state_and_statistic_scale_60': {'innovation_scale': 60.0, 'missing_scale': 90.0},
    'likelihood_multiplier_100': {'likelihood_scale_multiplier': 1.0},
    'likelihood_multiplier_200': {'likelihood_scale_multiplier': 2.0},
    'likelihood_slope_5': {'innovation_scale_slope': 5.0},
    'likelihood_slope_20': {'innovation_scale_slope': 20.0},
}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--channel-state', action='store_true')
    parser.add_argument('--sampling-study', action='store_true')
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    torch.set_num_threads(4)
    device = torch.device('cpu')
    args.output.mkdir(parents=True, exist_ok=False)
    start = time.monotonic()
    def log(phase, **values):
        row = {'phase': phase, 'elapsed_s':time.monotonic()-start, **values}
        with (args.output/'run.log').open('a') as stream:
            stream.write(json.dumps(row)+'\n')
        print(json.dumps(row), flush=True)
    cache = torch.load(ROOT/'data/processed/windows_60x30_v1.pt', mmap=True, weights_only=False)
    windows = 32 if args.smoke else 4096
    validation = load_split(cache, 1, windows, device, log)
    pilot = yaml.safe_load((PROTOCOL_ROOT/'research/manifests/pilot_v1.yaml').read_text())
    specs = corruption_conditions(pilot['corruptions'], 'unseen_test')
    conditions = {'clean':None, 'random_dropout_0.5':specs['random_dropout_0.5'],
                  'block_dropout_0.5':specs['block_dropout_0.5']}
    model = (ChannelStateKine('wo_pair') if args.channel_state else KineAblation('wo_pair')).eval()
    model.load_state_dict(torch.load(args.checkpoint, map_location=device, weights_only=True))
    settings = {f'K{count}':{'samples':count} for count in (32,64,128,256)} if args.sampling_study else SETTINGS
    attributes = {key:getattr(model,key) for values in settings.values() for key in values if key != 'samples'}
    sources = [Path(__file__).resolve(), ROOT/'scripts/kine_channel_state.py', ROOT/'scripts/kine_initialization.py',
               ROOT/'scripts/kine_availability.py', ROOT/'scripts/kine_centered_training.py', ROOT/'scripts/kine_ablation.py']
    results = {'status':'running', 'split':'validation', 'windows':windows, 'smoke':args.smoke,
               'predictive_samples':[32,64,128,256] if args.sampling_study else 128,
               'model':type(model).__name__,
               'checkpoint':str(args.checkpoint), 'checkpoint_sha256':hashlib.sha256(args.checkpoint.read_bytes()).hexdigest(),
               'sources':{str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in sources},
               'interpretation':'fixed-checkpoint inference sensitivity, not separately retrained models',
               'settings':settings, 'results':{}}
    with torch.no_grad():
        for name, setting in settings.items():
            samples = setting.get('samples',128)
            changes = {key:value for key,value in setting.items() if key != 'samples'}
            for key,value in (attributes | changes).items():
                setattr(model,key,value)
            results['results'][name] = {}
            for condition,spec in conditions.items():
                torch.manual_seed(20260916)
                collected, center_errors = {}, []
                for batch in TensorBatches(validation):
                    if spec is not None:
                        batch = apply_condition(batch,spec,pilot['seeds']['corruption_validation'])
                    prediction = model(batch,samples=samples)
                    center_errors.append((prediction.component_means.mean(1)-model._base(batch)[1]).abs().max())
                    for metric,values in prediction_scores(prediction,batch.targets,batch.target_mask).items():
                        collected.setdefault(metric,[]).append(values)
                metrics = {key:float(torch.cat(values).mean()) for key,values in collected.items()}
                metrics['CenterMeanMaxAbsError'] = float(torch.stack(center_errors).max())
                results['results'][name][condition] = metrics
                log('evaluation',setting=name,condition=condition,metrics=metrics)
                (args.output/'summary.json').write_text(json.dumps(results,indent=2))
    results['status'] = 'completed'
    (args.output/'summary.json').write_text(json.dumps(results,indent=2))
    log('completed')


if __name__ == '__main__':
    main()
