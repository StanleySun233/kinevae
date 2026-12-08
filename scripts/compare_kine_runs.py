import argparse
import hashlib
import json
from pathlib import Path

from kine_ablation import ROOT
import torch
from ais_rvae.evaluation.bootstrap import paired_cluster_bootstrap_macro_distribution


METRICS = ('ADE', 'FDE', 'EnergyScore', 'NLL')


def compare(first, second, replicates=10000, suite_filter=None, condition_filter=None):
    reports = [json.loads((path / 'summary.json').read_text()) for path in (first, second)]
    if any(report['status'] != 'completed' for report in reports):
        raise ValueError('Both runs must have completed evaluation')
    result = {'first': str(first), 'second': str(second),
              'difference': 'first minus second', 'cluster_unit': 'original trajectory segment',
              'bootstrap_replicates': replicates, 'confidence': 0.95, 'suites': {}}
    for suite, conditions in reports[0]['results'].items():
        if suite_filter is not None and suite != suite_filter:
            continue
        paired = []
        for name, entry in conditions.items():
            if condition_filter is not None and name != condition_filter:
                continue
            other = reports[1]['results'][suite][name]
            if entry['status'] != other['status']:
                raise ValueError(f'Condition status mismatch: {suite}/{name}')
            if entry['status'] != 'completed':
                continue
            records = [torch.load(path / 'predictions' / suite / name / 'predictions.pt',
                                  map_location='cpu', weights_only=True) for path in (first, second)]
            orders = [torch.argsort(record['example_ids']) for record in records]
            ids = [record['example_ids'][order] for record, order in zip(records, orders)]
            clusters = [record['cluster_indices'][order] for record, order in zip(records, orders)]
            if not torch.equal(ids[0], ids[1]) or not torch.equal(clusters[0], clusters[1]):
                raise ValueError(f'Window or cluster mismatch: {suite}/{name}')
            if ids[0].unique().numel() != ids[0].numel():
                raise ValueError(f'Duplicate window identity: {suite}/{name}')
            scores = [{metric: record['scores'][metric][order] for metric in METRICS
                       if metric in record['scores']} for record, order in zip(records, orders)]
            paired.append((scores, clusters[0]))
        if not paired:
            raise ValueError(f'No completed conditions selected in {suite}')
        estimates = {}
        for metric in METRICS:
            if not all(metric in scores[0] and metric in scores[1] for scores, _ in paired):
                continue
            a = [scores[0][metric] for scores, _ in paired]
            b = [scores[1][metric] for scores, _ in paired]
            clusters = [clusters for _, clusters in paired]
            distribution = paired_cluster_bootstrap_macro_distribution(a, b, clusters, replicates)
            estimates[metric] = {
                'first': float(torch.stack([x.mean() for x in a]).mean()),
                'second': float(torch.stack([x.mean() for x in b]).mean()),
                'difference': float(torch.stack([(x-y).mean() for x,y in zip(a,b)]).mean()),
                'lower': float(torch.quantile(distribution, 0.025)),
                'upper': float(torch.quantile(distribution, 0.975)),
            }
        result['suites'][suite] = estimates
    if not result['suites']:
        raise ValueError('No suites selected')
    if condition_filter is not None:
        result['condition'] = condition_filter
        result['windows'] = sum(clusters.numel() for _, clusters in paired)
        result['clusters'] = int(torch.cat([clusters for _, clusters in paired]).unique().numel())
    result['summary_sha256'] = {str(path):hashlib.sha256((path/'summary.json').read_bytes()).hexdigest()
                                for path in (first, second)}
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('first', type=Path)
    parser.add_argument('second', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--suite')
    parser.add_argument('--condition')
    args = parser.parse_args()
    if args.condition is not None and args.suite is None:
        parser.error('--condition requires --suite')
    torch.set_num_threads(4)
    result = compare(args.first, args.second, suite_filter=args.suite, condition_filter=args.condition)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('x') as stream:
        json.dump(result, stream, indent=2)
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
