import hashlib
import json
import subprocess
import time
from pathlib import Path

import torch
import yaml

from kine_ablation import ROOT
from kine_channel_state import ChannelStateKine
from kine_initialization import FirstObservedKine
from run_literature_baselines import load_split, TensorBatches, PROTOCOL_ROOT
from ais_rvae.evaluation.conditions import apply_condition, corruption_conditions


def main():
    torch.set_num_threads(4)
    output = ROOT/'research/artifacts/kine_component_ablation/channel_state_validation'
    output.mkdir(parents=True, exist_ok=False)
    start = time.monotonic()
    def log(phase, **values):
        row = {'phase':phase, 'elapsed_s':time.monotonic()-start, **values}
        with (output/'run.log').open('a') as stream:
            stream.write(json.dumps(row)+'\n')
        print(json.dumps(row), flush=True)
    cache = torch.load(ROOT/'data/processed/windows_60x30_v1.pt', mmap=True, weights_only=False)
    validation = load_split(cache, 1, 4096, torch.device('cpu'), log)
    pilot = yaml.safe_load((PROTOCOL_ROOT/'research/manifests/pilot_v1.yaml').read_text())
    conditions = {'clean':None, **corruption_conditions(pilot['corruptions'], 'train')}
    models = {'shared':FirstObservedKine('wo_pair'), 'channel_specific':ChannelStateKine('wo_pair')}
    sources = [Path(__file__).resolve(), ROOT/'scripts/kine_channel_state.py', ROOT/'scripts/kine_initialization.py']
    report = {'status':'running', 'split':'validation', 'windows':4096,
              'intervention':'state update only; no learned decoder or likelihood evaluation',
              'conditions':'registered training-level perturbations',
              'commit':subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
              'sources':{str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in sources},
              'results':{}}
    with torch.no_grad():
        for condition, spec in conditions.items():
            scores = {name:{'ADE':[], 'FDE':[]} for name in models}
            for batch in TensorBatches(validation):
                if spec is not None:
                    batch = apply_condition(batch, spec, pilot['seeds']['corruption_validation'])
                for name, model in models.items():
                    _, center = model._base(batch)
                    error = torch.linalg.vector_norm(center-batch.targets,dim=-1)
                    scores[name]['ADE'].append((error*batch.target_mask).sum(-1)/batch.target_mask.sum(-1))
                    indices = torch.arange(batch.horizon)[None].expand_as(batch.target_mask)
                    last = torch.where(batch.target_mask, indices, -1).amax(-1)
                    scores[name]['FDE'].append(error.gather(1,last[:,None]).squeeze(1))
            result = {name:{metric:float(torch.cat(values).mean()) for metric,values in metrics.items()}
                      for name,metrics in scores.items()}
            report['results'][condition] = result
            log('evaluation',condition=condition,results=result)
            (output/'summary.json').write_text(json.dumps(report,indent=2))
    report['status'] = 'completed'
    (output/'summary.json').write_text(json.dumps(report,indent=2))
    log('completed')


if __name__ == '__main__':
    main()
