import argparse
import hashlib
import json
import subprocess
import time
from pathlib import Path

import torch
import yaml

from kine_matched import AnchorStudentT, interval_scores, observation_support
from kine_channel_state import ChannelStateKine
from kine_ablation import ROOT
from run_literature_baselines import load_split, TensorBatches, suites, PROTOCOL_ROOT, DATA
from ais_rvae.evaluation.conditions import apply_condition, natural_regime_mask, select_batch
from ais_rvae.evaluation.runner import prediction_scores
from experiment_device import monitor_device, select_device
from ais_rvae.runtime.trainer import _validate


@torch.no_grad()
def evaluate(model, data, samples, output, pilot, log):
    model.eval()
    results = {}
    diagnostic_model = ChannelStateKine('wo_pair').to(data.observations.device).eval()
    for suite, conditions in suites(pilot).items():
        torch.manual_seed(20260916)
        results[suite] = {}
        for name, (spec, selector) in conditions.items():
            scores, metadata = {}, {}
            for batch in TensorBatches(data):
                if spec is not None:
                    batch = apply_condition(batch, spec, pilot['seeds']['corruption_test'])
                if selector is not None:
                    mask = natural_regime_mask(batch, selector) if isinstance(selector, str) else batch.region_indices == selector
                    if not mask.any():
                        continue
                    batch = select_batch(batch, mask)
                prediction = model(batch, samples=samples)
                row = prediction_scores(prediction, batch.targets, batch.target_mask)
                row.update(interval_scores(prediction, batch))
                row['Support'] = observation_support(batch)
                row['Disagreement'] = diagnostic_model.observation_innovation(batch)
                for metric, value in row.items():
                    scores.setdefault(metric, []).append(value.cpu())
                for key in ('example_ids', 'track_indices', 'cluster_indices', 'region_indices'):
                    metadata.setdefault(key, []).append(getattr(batch, key).cpu())
            if not metadata:
                results[suite][name] = {'status': 'unsupported_empty_slice', 'count': 0}
                continue
            combined = {key: torch.cat(value) for key, value in scores.items()}
            path = output / 'predictions' / suite / name
            path.mkdir(parents=True)
            torch.save({'scores': combined, **{key: torch.cat(value) for key, value in metadata.items()}}, path / 'predictions.pt')
            metrics = {key: float(value.float().mean()) for key, value in combined.items()}
            results[suite][name] = {'status': 'completed', 'count': combined['ADE'].numel(), 'metrics': metrics}
            log('evaluation', suite=suite, condition=name, metrics=metrics)
            (output / 'evaluation.json').write_text(json.dumps(results, indent=2))
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', choices=('full', 'anchor_student_t'), default='full')
    parser.add_argument('--device', default="0")
    parser.add_argument('--smoke', action='store_true')
    parser.add_argument('--checkpoint', type=Path)
    parser.add_argument('--validation-only', action='store_true')
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    if args.validation_only and args.checkpoint is None:
        parser.error('--validation-only requires --checkpoint')
    torch.set_num_threads(4)
    device, physical = select_device(args.device)
    settings = {'steps': 20, 'train_windows': 1024, 'validation_windows': 128, 'test_windows': 128, 'samples': 8} if args.smoke else {
        'steps': 10000, 'train_windows': 100000, 'validation_windows': 4096, 'test_windows': 4096, 'samples': 128}
    output = args.output or ROOT / 'runs' / 'model' / (args.model + ('_smoke' if args.smoke else ''))
    output.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    def log(phase, **values):
        row = {'phase': phase, 'elapsed_s': time.monotonic() - started, **values}
        with (output / 'run.log').open('a') as stream:
            stream.write(json.dumps(row) + '\n')
        print(json.dumps(row), flush=True)
    sources = list((ROOT / 'scripts').glob('kine_*.py')) + [Path(__file__), ROOT / 'scripts/run_literature_baselines.py']
    sources += list((PROTOCOL_ROOT / 'src/ais_rvae').rglob('*.py'))
    lineage = {'model': args.model, 'settings': settings, 'training_seed': 17, 'selection': 'clean validation horizon-wise marginal energy score',
               'device': physical, 'torch': torch.__version__, 'checkpoint': str(args.checkpoint) if args.checkpoint else None,
               'commit': subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip(),
               'sources': {str(path.relative_to(ROOT)): hashlib.sha256(path.read_bytes()).hexdigest() for path in sources}}
    (output / 'lineage.json').write_text(json.dumps(lineage, indent=2))
    (output / 'status.json').write_text(json.dumps({'status': 'running'}))
    try:
        with monitor_device(output / 'gpu.csv', physical):
            cache = DATA
            train = load_split(cache, 0, settings['train_windows'], device, log, augment=True) if args.checkpoint is None else None
            if args.checkpoint is None or args.validation_only:
                validation = load_split(cache, 1, settings['validation_windows'], device, log)
            torch.manual_seed(17)
            model = AnchorStudentT() if args.model == 'anchor_student_t' else ChannelStateKine('wo_pair')
            model.to(device)
            lineage['parameters'] = sum(p.numel() for p in model.parameters())
            if args.checkpoint is not None:
                model.load_state_dict(torch.load(args.checkpoint, map_location=device, weights_only=True))
                lineage['checkpoint_sha256'] = hashlib.sha256(args.checkpoint.read_bytes()).hexdigest()
                lineage['training_steps'] = 0
                best = None
                if args.validation_only:
                    best, ade = _validate(model, TensorBatches(validation), device, settings['samples'], None)
                    log('validation', energy_score=best, ade=ade)
                    (output / 'lineage.json').write_text(json.dumps(lineage, indent=2))
                    (output / 'summary.json').write_text(json.dumps({
                        'status': 'completed', 'lineage': lineage, 'validation_energy': best, 'validation_ade': ade,
                    }, indent=2))
                    (output / 'status.json').write_text(json.dumps({'status': 'completed'}))
                    log('completed')
                    return
            else:
                optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
                best, step = float('inf'), 0
                while step < settings['steps']:
                    model.train()
                    order = torch.randperm(train.batch_size, device=device)
                    for start in range(0, train.batch_size, 256):
                        batch = select_batch(train, order[start:start + 256])
                        optimizer.zero_grad(set_to_none=True)
                        losses = model.loss(batch)
                        if not torch.isfinite(losses['total']):
                            raise FloatingPointError(f'nonfinite loss at step {step}')
                        losses['total'].backward()
                        optimizer.step()
                        step += 1
                        if step % 20 == 0:
                            log('training', step=step, **{key: float(value.detach()) for key, value in losses.items()})
                        if step >= settings['steps']:
                            break
                    energy, ade = _validate(model, TensorBatches(validation), device, settings['samples'], None)
                    improved = energy < best
                    if improved:
                        best = energy
                        torch.save(model.state_dict(), output / 'best.pt')
                    torch.save({'model': model.state_dict(), 'optimizer': optimizer.state_dict(), 'step': step}, output / 'last.pt')
                    log('validation', step=step, energy_score=energy, ade=ade, saved=improved)
                model.load_state_dict(torch.load(output / 'best.pt', map_location=device, weights_only=True))
                lineage['training_steps'] = step
            (output / 'lineage.json').write_text(json.dumps(lineage, indent=2))
            test = load_split(cache, 2, settings['test_windows'], device, log)
            pilot = yaml.safe_load((PROTOCOL_ROOT / 'research/manifests/pilot_v1.yaml').read_text())
            results = evaluate(model, test, settings['samples'], output, pilot, log)
            (output / 'summary.json').write_text(json.dumps({'status': 'completed', 'lineage': lineage, 'validation_energy': best, 'results': results}, indent=2))
            (output / 'status.json').write_text(json.dumps({'status': 'completed'}))
            log('completed')
    except Exception as error:
        (output / 'status.json').write_text(json.dumps({'status': 'failed', 'error': repr(error)}))
        raise


if __name__ == '__main__':
    main()
