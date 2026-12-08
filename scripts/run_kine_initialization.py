import argparse
import hashlib
import json
import subprocess
import time
from pathlib import Path

from kine_initialization import FirstObservedKine
from kine_availability import AvailabilityKine
from kine_centered_training import CenteredTrainingKine
from kine_channel_state import ChannelStateKine
from kine_consensus import ConsensusKine
from kine_ablation import ROOT
from run_literature_baselines import load_split, TensorBatches, evaluate, PROTOCOL_ROOT
from ais_rvae.evaluation.conditions import select_batch
from ais_rvae.runtime.devices import GPUMonitor, observe_gpus, select_device_row, verify_cuda_device
from ais_rvae.runtime.trainer import _validate
import torch
import yaml


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--device', type=int, choices=(0,1), required=True)
    parser.add_argument('--smoke', action='store_true')
    parser.add_argument('--availability', action='store_true')
    parser.add_argument('--centered-training', action='store_true')
    parser.add_argument('--channel-state', action='store_true')
    parser.add_argument('--consensus', action='store_true')
    parser.add_argument('--component', default='wo_pair',
                        choices=('wo_pair','wo_anchor','wo_latent','wo_likelihood','base_kl','anchor_only','likelihood_only','wo_consensus','wo_diversity'))
    args = parser.parse_args()
    torch.set_num_threads(4)
    physical = select_device_row(observe_gpus(), (args.device,))
    device = torch.device(f'cuda:{verify_cuda_device(physical)}')
    manifest = yaml.safe_load((ROOT/'research/manifests/kine_component_ablation.yaml').read_text())
    settings = manifest['smoke'] if args.smoke else manifest['formal']
    variant = 'centered_training' if args.centered_training else ('availability' if args.availability else 'first_observed')
    if args.channel_state:
        variant = 'channel_state'
    if args.consensus:
        variant = 'consensus'
    if args.component != 'wo_pair':
        variant += '_' + args.component
    output = ROOT/manifest['output']/(variant + ('_smoke' if args.smoke else ''))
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
               ROOT/'scripts/kine_centered_training.py', ROOT/'scripts/kine_channel_state.py', ROOT/'scripts/kine_consensus.py']
    lineage = {'variant':variant, 'component':args.component, 'settings':settings, 'device':physical,
               'torch':torch.__version__, 'commit':subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
               'sources':{str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in sources}}
    (output/'lineage.json').write_text(json.dumps(lineage,indent=2))
    (output/'status.json').write_text(json.dumps({'status':'running'}))
    try:
        with GPUMonitor(output/'gpu.csv',physical):
            cache = torch.load(ROOT/manifest['cache'],mmap=True,weights_only=False)
            clean = load_split(cache,0,settings['train_windows'],device,log)
            corrupted = load_split(cache,0,settings['train_windows'],device,log,augment=True)
            validation = load_split(cache,1,settings['validation_windows'],device,log)
            test = load_split(cache,2,settings['test_windows'],device,log)
            pilot = yaml.safe_load((PROTOCOL_ROOT/'research/manifests/pilot_v1.yaml').read_text())
            torch.manual_seed(17)
            model_class = CenteredTrainingKine if args.centered_training else (AvailabilityKine if args.availability else FirstObservedKine)
            if args.channel_state:
                model_class = ChannelStateKine
            if args.consensus:
                model_class = ConsensusKine
            model = model_class(args.component).to(device)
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
