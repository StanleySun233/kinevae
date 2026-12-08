import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FormatStrFormatter, MaxNLocator


ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS = ROOT / 'research/artifacts'
COMPARISONS = ARTIFACTS / 'kine_component_ablation/comparisons'
OUTPUT = ROOT / 'paper/figures'
SUITES = ('common_protocol', 'unseen_corruption', 'natural_regimes', 'temporal_region_slices')
LABELS = ('Common', 'Unseen', 'Natural', 'Temporal')
METRICS = ('ADE', 'FDE', 'EnergyScore', 'NLL')
BASELINES = {
    'Student-t CVAE': ('student_t_matched_10k', 'student_t_10k'),
    'GRU-CVAE': ('gru_cvae_matched_10k', 'gru_cvae_10k'),
    'SocialVAE': ('socialvae_split_isolated_10k', 'socialvae_split_isolated_10k'),
    't3VAE': ('t3vae_extended', 't3vae_10k'),
    'SeNeVA': ('seneva_matched_10k', None),
    'TARFVAE': ('tarfvae_matched_10k', 'tarfvae_10k'),
    'K2VAE': ('k2vae_upstream_identity_10k', None),
    'COFE': ('cofe_matched_10k', None),
}


def comparison_rows():
    summaries = {name: json.loads((ARTIFACTS / 'literature_expansion_20260918' / run / 'summary.json').read_text())
                 for name, (run, _) in BASELINES.items()}
    assert all(report['status'] == 'completed' for report in summaries.values())
    rows = []
    for metric in METRICS:
        for suite in SUITES:
            values = {}
            for name, report in summaries.items():
                conditions = [row['metrics'] for row in report['results'][suite].values()
                              if row['status'] == 'completed']
                if all(metric in row for row in conditions):
                    values[name] = sum(row[metric] for row in conditions) / len(conditions)
            best = min(values, key=values.get)
            source = COMPARISONS / f'channel_state_vs_{BASELINES[best][1]}.json'
            result = json.loads(source.read_text())
            estimate = result['suites'][suite][metric]
            assert abs(estimate['second'] - values[best]) < 0.001
            assert estimate['lower'] <= estimate['upper']
            rows.append({'metric': metric, 'suite': suite, 'baseline': best,
                         'source': str(source.relative_to(ROOT)), **estimate})
    return rows


def main():
    rows = comparison_rows()
    plt.rcParams.update({'font.family': 'serif', 'font.serif': ['DejaVu Serif'],
                         'font.size': 9, 'axes.titlesize': 9, 'axes.labelsize': 9,
                         'xtick.labelsize': 9, 'ytick.labelsize': 9,
                         'pdf.fonttype': 42, 'ps.fonttype': 42})
    figure, axes = plt.subplots(1, 4, figsize=(7.0, 1.55), constrained_layout=True)
    titles = ('(a) ADE (m)', '(b) FDE (m)', '(c) ES', '(d) mNLL')
    for axis, metric, title in zip(axes.flat, METRICS, titles):
        axis.axvline(0, color='#525252', linewidth=0.6, linestyle='--')
        for index, row in enumerate(row for row in rows if row['metric'] == metric):
            value, lower, upper = (row[key] for key in ('difference', 'lower', 'upper'))
            axis.errorbar(value, index, xerr=[[value-lower], [upper-value]],
                          fmt='o', color='#24598a', markersize=3,
                          markerfacecolor='white' if lower <= 0 <= upper else '#24598a',
                          capsize=2, elinewidth=1)
        axis.set_yticks(range(4), LABELS if metric == 'ADE' else ('', '', '', ''))
        axis.set_ylim(3.5, -0.5)
        axis.set_title(title, loc='left', pad=4)
        axis.xaxis.set_major_locator(MaxNLocator(3))
        axis.xaxis.set_major_formatter(FormatStrFormatter('%.0f'))
        axis.tick_params(length=2, width=0.5)
        axis.spines[['top', 'right']].set_visible(False)
        axis.spines[['left', 'bottom']].set_linewidth(0.5)
        axis.grid(axis='y', color='#e5e7eb', linewidth=0.4)
        axis.set_axisbelow(True)
    OUTPUT.mkdir(exist_ok=True)
    for extension in ('pdf', 'png'):
        figure.savefig(OUTPUT / f'comparison_intervals.{extension}', dpi=350)
    (OUTPUT / 'comparison_intervals.json').write_text(json.dumps(rows, indent=2) + '\n')
    print(json.dumps({'figure': str(OUTPUT / 'comparison_intervals.pdf'), 'comparisons': len(rows)}))


if __name__ == '__main__':
    main()
