import argparse
import hashlib
import json
from dataclasses import replace
from pathlib import Path

from kine_availability import AvailabilityKine
from kine_channel_state import ChannelStateKine
from kine_ablation import ROOT
from run_literature_baselines import load_split, PROTOCOL_ROOT
from ais_rvae.evaluation.conditions import apply_condition, corruption_conditions
import torch
import yaml


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--channel-state', action='store_true')
    args = parser.parse_args()
    torch.set_num_threads(4)
    cache = torch.load(ROOT/'data/processed/windows_60x30_v1.pt',mmap=True,weights_only=False)
    batch = load_split(cache,1,4096,torch.device('cpu'),lambda *args,**kwargs:None)
    model = (ChannelStateKine('wo_pair') if args.channel_state else AvailabilityKine('wo_pair')).eval()
    pilot = yaml.safe_load((PROTOCOL_ROOT/'research/manifests/pilot_v1.yaml').read_text())
    conditions = corruption_conditions(pilot['corruptions'], 'unseen_test')
    result = {'split':'validation','windows':4096,'intervention':'retain suffix reports; statistic diagnostic, not forecast performance',
              'sources':{str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest()
                         for p in [Path(__file__).resolve(),ROOT/'scripts/kine_availability.py',ROOT/'scripts/kine_initialization.py',
                                   ROOT/'scripts/kine_channel_state.py']},
              'model':type(model).__name__,
              'results':{}}
    with torch.no_grad():
        for keep in (0,1,2,5,15,60,'random_dropout_0.5','block_dropout_0.5'):
            if isinstance(keep,str):
                selected = apply_condition(batch,conditions[keep],pilot['seeds']['corruption_validation'])
                mask = selected.observation_mask
            else:
                mask = batch.observation_mask.clone()
                mask[:, :batch.history_length-keep] = False
                selected = replace(batch,observation_mask=mask,observations=torch.where(mask,batch.observations,0.0))
            seen_p = mask[:,:,:2].all(-1).long().cummax(1).values.bool()
            seen_v = mask[:,:,2:].all(-1).long().cummax(1).values.bool()
            usable = mask[:,1:].all(-1) & seen_p[:,:-1] & seen_v[:,:-1]
            q = model.observation_innovation(selected)
            a,c = model.availability_factors(selected,q)
            values = {'q':q,'original_a':model.latent_temperature_factor(q),
                      'original_c':model.innovation_calibration_factor(q),'a':a,'c':c,'kl_mean_multiplier':a.pow(-2),
                      'usable_transitions':usable.float().sum(-1),'support':usable.float().mean(-1)}
            result['results'][str(keep)] = {
                key:{'mean':float(value.mean()),'min':float(value.min()),'max':float(value.max())}
                for key,value in values.items()}
    args.output.parent.mkdir(parents=True,exist_ok=True)
    with args.output.open('x') as stream:
        json.dump(result,stream,indent=2)
    print(json.dumps(result,indent=2))


if __name__ == '__main__':
    main()
