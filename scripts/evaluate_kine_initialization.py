import argparse
import hashlib
import json
import time
from pathlib import Path

from kine_initialization import FirstObservedKine
from kine_availability import AvailabilityKine
from kine_ablation import KineAblation, ROOT
from run_literature_baselines import load_split, TensorBatches, PROTOCOL_ROOT
from ais_rvae.evaluation.conditions import apply_condition, corruption_conditions
from ais_rvae.evaluation.runner import prediction_scores
import torch
import yaml


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--availability', action='store_true')
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(4)
    start = time.monotonic()
    def log(phase, **values):
        row = {'phase':phase, 'elapsed_s':time.monotonic()-start, **values}
        with (args.output/'run.log').open('a') as stream:
            stream.write(json.dumps(row)+'\n')
        print(json.dumps(row), flush=True)
    cache = torch.load(ROOT/'data/processed/windows_60x30_v1.pt', mmap=True, weights_only=False)
    validation = load_split(cache, 1, 4096, torch.device('cpu'), log)
    pilot = yaml.safe_load((PROTOCOL_ROOT/'research/manifests/pilot_v1.yaml').read_text())
    specs = corruption_conditions(pilot['corruptions'], 'unseen_test')
    conditions = {'clean':None, 'random_dropout_0.5':specs['random_dropout_0.5'],
                  'block_dropout_0.5':specs['block_dropout_0.5']}
    weights = torch.load(args.checkpoint, map_location='cpu', weights_only=True)
    summary = {'status':'running', 'split':'validation', 'windows':4096, 'samples':128,
               'checkpoint':str(args.checkpoint), 'checkpoint_sha256':hashlib.sha256(args.checkpoint.read_bytes()).hexdigest(),
               'sources':{str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest()
                          for p in [Path(__file__).resolve(), ROOT/'scripts/kine_initialization.py', ROOT/'scripts/kine_availability.py']},
               'intervention':'fixed-checkpoint availability factors' if args.availability else 'fixed-checkpoint first-observed initialization',
               'retrained':False, 'results':{}}
    models = [('first_observed',FirstObservedKine('wo_pair')), ('availability',AvailabilityKine('wo_pair'))] if args.availability else [
        ('original',KineAblation('wo_pair')), ('first_observed',FirstObservedKine('wo_pair'))]
    with torch.no_grad():
        for name, model in models:
            model.load_state_dict(weights)
            model.eval()
            summary['results'][name] = {}
            for condition, spec in conditions.items():
                torch.manual_seed(20260916)
                collected, discrepancies = {}, []
                for batch in TensorBatches(validation):
                    if spec is not None:
                        batch = apply_condition(batch, spec, pilot['seeds']['corruption_validation'])
                    prediction = model(batch, samples=128)
                    discrepancies.append(model.observation_innovation(batch))
                    for metric, values in prediction_scores(prediction,batch.targets,batch.target_mask).items():
                        collected.setdefault(metric,[]).append(values)
                metrics = {key:float(torch.cat(values).mean()) for key,values in collected.items()}
                q = torch.cat(discrepancies)
                row = {'metrics':metrics, 'mean_q':float(q.mean()), 'median_q':float(q.median())}
                summary['results'][name][condition] = row
                log('evaluation',model=name,condition=condition,**row)
                (args.output/'summary.json').write_text(json.dumps(summary,indent=2))
    summary['status'] = 'completed'
    (args.output/'summary.json').write_text(json.dumps(summary,indent=2))
    log('completed')


if __name__ == '__main__':
    main()
