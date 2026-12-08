import argparse
import hashlib
import json
from pathlib import Path

from run_literature_baselines import ROOT, PROTOCOL_ROOT, load_split
from k2vae_adapter import K2VAEAdapter
from ais_rvae.evaluation.conditions import apply_condition, corruption_conditions
from ais_rvae.evaluation.runner import prediction_scores
import torch
import yaml


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(4)
    cache = torch.load(ROOT/'data/processed/windows_60x30_v1.pt',mmap=True,weights_only=False)
    batch = load_split(cache,1,256,torch.device('cpu'),lambda *args,**kwargs:None)
    pilot = yaml.safe_load((PROTOCOL_ROOT/'research/manifests/pilot_v1.yaml').read_text())
    specs = corruption_conditions(pilot['corruptions'],'unseen_test')
    model = K2VAEAdapter().eval()
    model.load_state_dict(torch.load(args.checkpoint,map_location='cpu',weights_only=True))
    result = {'split':'validation','windows':256,'samples':128,
              'checkpoint_sha256':hashlib.sha256(args.checkpoint.read_bytes()).hexdigest(),'results':{}}
    with torch.no_grad():
        for name in ('clean','position_100m','random_dropout_0.5','block_dropout_0.5'):
            data = batch if name=='clean' else apply_condition(batch,specs[name],pilot['seeds']['corruption_validation'])
            torch.manual_seed(20260916)
            prediction = model(data,samples=128)
            scores = prediction_scores(prediction,data.targets,data.target_mask)
            means,scales = prediction.component_means.double(),prediction.likelihood_scale.double()
            weights = prediction.component_logits.double().log_softmax(1)
            log_density = torch.distributions.Normal(means,scales).log_prob(data.targets.double()[:,None]).sum(-1)
            per_horizon = -torch.logsumexp(log_density+weights[:,:,None],dim=1)
            independent = (per_horizon*data.target_mask).sum(-1)/data.target_mask.sum(-1)
            scale = prediction.likelihood_scale.flatten()
            result['results'][name] = {
                'metrics':{key:float(value.mean()) for key,value in scores.items()},
                'independent_double_nll':float(independent.mean()),
                'max_relative_nll_difference':float(((scores['NLL'].double()-independent).abs()/independent.abs().clamp_min(1)).max()),
                'scale_min_m':float(scale.min()),'scale_median_m':float(scale.median()),
                'scale_p95_m':float(torch.quantile(scale,0.95)),'scale_max_m':float(scale.max()),
                'fraction_scale_below_1m':float((scale<1).float().mean()),
                'fraction_scale_above_10km':float((scale>10000).float().mean()),
                'worst_window_nll':float(independent.max()),
            }
    args.output.parent.mkdir(parents=True,exist_ok=True)
    with args.output.open('x') as stream:
        json.dump(result,stream,indent=2)
    print(json.dumps(result,indent=2))


if __name__ == '__main__':
    main()
