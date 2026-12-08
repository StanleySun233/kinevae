import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import time

from kine_ablation import KineAblation, VARIANTS, ROOT
from run_literature_baselines import load_split, TensorBatches, evaluate, PROTOCOL_ROOT
import torch
import yaml
from ais_rvae.evaluation.conditions import select_batch
from ais_rvae.runtime.devices import GPUMonitor, observe_gpus, select_device_row, verify_cuda_device
from ais_rvae.runtime.trainer import _validate


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--variants', nargs='+', choices=VARIANTS, required=True)
    parser.add_argument('--device', type=int, choices=(0, 1), required=True)
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    torch.set_num_threads(4)
    physical = select_device_row(observe_gpus(), (args.device,))
    device = torch.device(f'cuda:{verify_cuda_device(physical)}')
    manifest = yaml.safe_load((ROOT / 'research/manifests/kine_component_ablation.yaml').read_text())
    settings = manifest['smoke'] if args.smoke else manifest['formal']
    cache = torch.load(ROOT / manifest['cache'], mmap=True, weights_only=False)
    def preparation(phase, **values):
        print(json.dumps({'phase': phase, **values}), flush=True)
    clean = load_split(cache, 0, settings['train_windows'], device, preparation)
    corrupted = load_split(cache, 0, settings['train_windows'], device, preparation, augment=True)
    validation = load_split(cache, 1, settings['validation_windows'], device, preparation)
    test = load_split(cache, 2, settings['test_windows'], device, preparation)
    pilot = yaml.safe_load((PROTOCOL_ROOT / 'research/manifests/pilot_v1.yaml').read_text())
    for variant in args.variants:
        output = ROOT / manifest['output'] / (variant + ('_smoke' if args.smoke else ''))
        output.mkdir(parents=True, exist_ok=False)
        start = time.monotonic()
        def log(phase, **values):
            row = {'phase': phase, 'elapsed_s': time.monotonic() - start, **values}
            with (output / 'run.log').open('a') as stream:
                stream.write(json.dumps(row) + '\n')
            print(json.dumps(row), flush=True)
        sources = [Path(__file__), ROOT / 'scripts/kine_ablation.py',
                   ROOT / 'scripts/run_literature_baselines.py',
                   PROTOCOL_ROOT / 'src/ais_rvae/models/adaptive_residual_vae.py',
                   ROOT / 'research/manifests/kine_component_ablation.yaml']
        lineage = {'variant': variant, 'settings': settings, 'device': physical,
                   'torch': torch.__version__, 'commit': subprocess.check_output(
                       ['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip(),
                   'sources': {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in sources}}
        (output / 'lineage.json').write_text(json.dumps(lineage, indent=2))
        (output / 'status.json').write_text(json.dumps({'status': 'running'}))
        try:
            with GPUMonitor(output / 'gpu.csv', physical):
                torch.manual_seed(17)
                model = KineAblation(variant).to(device)
                optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
                best, step = float('inf'), 0
                while step < settings['steps']:
                    model.train()
                    order = torch.randperm(clean.batch_size, device=device)
                    for start_row in range(0, clean.batch_size, 256):
                        indices = order[start_row:start_row + 256]
                        batch = select_batch(corrupted, indices)
                        paired = select_batch(clean, indices)
                        optimizer.zero_grad(set_to_none=True)
                        losses = model.loss(batch, paired_batch=paired)
                        if not torch.isfinite(losses['total']):
                            raise FloatingPointError(f'nonfinite loss at step {step}')
                        losses['total'].backward()
                        optimizer.step()
                        step += 1
                        if step % 20 == 0:
                            log('training', step=step, **{k:float(v.detach()) for k,v in losses.items()})
                        if step >= settings['steps']:
                            break
                    energy, ade = _validate(model, TensorBatches(validation), device, settings['samples'], None)
                    improved = energy < best
                    if improved:
                        best = energy
                        torch.save(model.state_dict(), output / 'best.pt')
                    torch.save({'model':model.state_dict(), 'optimizer':optimizer.state_dict(), 'step':step}, output / 'last.pt')
                    log('validation', step=step, energy_score=energy, ade=ade, saved=improved)
                model.load_state_dict(torch.load(output / 'best.pt', map_location=device, weights_only=True))
                results = evaluate(model, test, settings['samples'], output, pilot, log)
                (output / 'summary.json').write_text(json.dumps({'status':'completed', 'lineage':lineage, 'validation_energy':best, 'results':results}, indent=2))
                (output / 'status.json').write_text(json.dumps({'status':'completed'}))
                log('completed', steps=step)
        except Exception as error:
            (output / 'status.json').write_text(json.dumps({'status':'failed', 'error':repr(error)}))
            raise


if __name__ == '__main__':
    main()
