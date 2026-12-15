import argparse
import hashlib
import json
import subprocess
import time
from pathlib import Path

from kine_centered_training import CenteredTrainingKine
from kine_channel_state import ChannelStateKine
from kine_ablation import ROOT
from run_literature_baselines import load_split, TensorBatches, evaluate, PROTOCOL_ROOT, DATA
from ais_rvae.evaluation.conditions import select_batch
from experiment_device import monitor_device, select_device
from ais_rvae.runtime.trainer import _validate
import torch
import yaml


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--device', default="0")
    parser.add_argument('--smoke', action='store_true')
    variants = {
        'full': (ChannelStateKine, 'wo_pair'),
        'no_state_anchoring': (ChannelStateKine, 'wo_anchor'),
        'shared_state_update': (CenteredTrainingKine, 'wo_pair'),
        'no_maneuver_response': (ChannelStateKine, 'anchor_only'),
        'no_track_spread': (ChannelStateKine, 'wo_latent'),
        'no_report_tolerance': (ChannelStateKine, 'wo_likelihood'),
    }
    parser.add_argument('--variant', choices=variants, required=True)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    torch.set_num_threads(4)
    device, physical = select_device(args.device)
    manifest = yaml.safe_load((ROOT/'research/manifests/kine_component_ablation.yaml').read_text())
    settings = manifest['smoke'] if args.smoke else manifest['formal']
    model_class, component = variants[args.variant]
    output = args.output or ROOT/'runs'/'ablation'/(args.variant + ('_smoke' if args.smoke else ''))
    output.mkdir(parents=True, exist_ok=False)
    start = time.monotonic()
    def log(phase, **values):
        row = {'phase':phase, 'elapsed_s':time.monotonic()-start, **values}
        with (output/'run.log').open('a') as stream:
            stream.write(json.dumps(row)+'\n')
        print(json.dumps(row), flush=True)
    sources = [Path(__file__).resolve(), ROOT/'scripts/kine_initialization.py', ROOT/'scripts/kine_ablation.py',
               ROOT/'scripts/run_literature_baselines.py', PROTOCOL_ROOT/'src/ais_rvae/models/adaptive_residual_vae.py',
               ROOT/'research/manifests/kine_component_ablation.yaml', ROOT/'scripts/kine_availability.py',
               ROOT/'scripts/kine_centered_training.py', ROOT/'scripts/kine_channel_state.py']
    lineage = {'variant':args.variant, 'component':component, 'settings':settings, 'device':physical,
               'torch':torch.__version__, 'commit':subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
               'sources':{str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in sources}}
    (output/'lineage.json').write_text(json.dumps(lineage,indent=2))
    (output/'status.json').write_text(json.dumps({'status':'running'}))
    try:
        with monitor_device(output/'gpu.csv',physical):
            cache = DATA
            clean = load_split(cache,0,settings['train_windows'],device,log)
            corrupted = load_split(cache,0,settings['train_windows'],device,log,augment=True)
            validation = load_split(cache,1,settings['validation_windows'],device,log)
            test = load_split(cache,2,settings['test_windows'],device,log)
            pilot = yaml.safe_load((PROTOCOL_ROOT/'research/manifests/pilot_v1.yaml').read_text())
            torch.manual_seed(17)
            model = model_class(component).to(device)
            optimizer = torch.optim.AdamW(model.parameters(),lr=3e-4,weight_decay=1e-4)
            best,step = float('inf'),0
            while step < settings['steps']:
                model.train()
                order = torch.randperm(clean.batch_size,device=device)
                for start_row in range(0,clean.batch_size,256):
                    indices = order[start_row:start_row+256]
                    batch = select_batch(corrupted,indices)
                    optimizer.zero_grad(set_to_none=True)
                    losses = model.loss(batch)
                    if not torch.isfinite(losses['total']):
                        raise FloatingPointError(f'nonfinite loss at step {step}')
                    losses['total'].backward()
                    optimizer.step()
                    step += 1
                    if step % 20 == 0:
                        log('training',step=step,**{k:float(v.detach()) for k,v in losses.items()})
                    if step >= settings['steps']:
                        break
                energy,ade = _validate(model,TensorBatches(validation),device,settings['samples'],None)
                improved = energy < best
                if improved:
                    best = energy
                    torch.save(model.state_dict(),output/'best.pt')
                torch.save({'model':model.state_dict(),'optimizer':optimizer.state_dict(),'step':step},output/'last.pt')
                log('validation',step=step,energy_score=energy,ade=ade,saved=improved)
            model.load_state_dict(torch.load(output/'best.pt',map_location=device,weights_only=True))
            results = evaluate(model,test,settings['samples'],output,pilot,log)
            (output/'summary.json').write_text(json.dumps({'status':'completed','lineage':lineage,'validation_energy':best,'results':results},indent=2))
            (output/'status.json').write_text(json.dumps({'status':'completed'}))
            log('completed',steps=step)
    except Exception as error:
        (output/'status.json').write_text(json.dumps({'status':'failed','error':repr(error)}))
        raise


if __name__ == '__main__':
    main()
