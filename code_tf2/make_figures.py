# make_figures.py: every results graph and table of the final delivery, built from the run summaries.
# Run from code_tf2 after run_final.ps1:   python make_figures.py
# Reads  results_final\<dataset>\*summary.json   (written by run_baseline.py)
# Writes results_final\figures\*.png (slides, poster, website) and results_final\figures\table_<dataset>.md
import glob
import json
import os

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

RES = 'results_final'
FIG = os.path.join(RES, 'figures')
os.makedirs(FIG, exist_ok=True)
plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False})

# ---------- load: one entry per (dataset, classifier) -> method key -> metrics ----------
# method keys: baseline, filter, rank, action, topk, diverse (GAT on the full graph),
#              lin_filter, lin_rank (Milestone 1), dag_filter, dag_rank (one DAG-GNN graph),
#              stab_filter, stab_rank (graph uncertainty: bootstrap DAG-GNN graphs)
PREFIX = {'gat_full': '', 'linear_lingam': 'lin_', 'daggnn_gat': 'dag_', 'stable_gat': 'stab_'}
R = {}
for f in glob.glob(os.path.join(RES, '*', '*summary.json')):
    s = json.load(open(f))
    data = s['data'] + ('_mlp' if '_mlp_' in os.path.basename(f) else '')
    pre = PREFIX.get(s['dep_model'])
    if pre is None:
        continue
    for m, v in s['methods'].items():
        if m == 'baseline' and pre:
            continue                       # the baseline is the same in every run: keep the GAT run's one
        R.setdefault(data, {})[pre + m] = v
    if s['dep_model'] == 'linear_lingam' and 'baseline' not in R.get(data, {}):
        R.setdefault(data, {})['baseline'] = s['methods'].get('baseline')
print('found:', {k: sorted(v) for k, v in R.items()})

LABEL = {'baseline': 'Baseline (C-CHVAE)', 'lin_filter': 'Linear filter (M1)', 'lin_rank': 'Linear rank (M1)',
         'filter': 'GAT filter', 'rank': 'GAT rank', 'action': 'GAT filter + actionability',
         'topk': 'Top-3', 'diverse': 'Diverse-3', 'dag_filter': 'GAT filter, 1 DAG-GNN graph',
         'dag_rank': 'GAT rank, 1 DAG-GNN graph', 'stab_filter': 'GAT filter, stable graphs',
         'stab_rank': 'GAT rank, stable graphs'}
COLOR = {'baseline': '#8c8c8c', 'lin_filter': '#c7b3e5', 'lin_rank': '#e2d6f2', 'filter': '#5b3f8c',
         'rank': '#9a82c4', 'action': '#2a9d8f', 'topk': '#e9c46a', 'diverse': '#e76f51',
         'dag_filter': '#f4a261', 'dag_rank': '#f6c89f', 'stab_filter': '#264653', 'stab_rank': '#6a8d92'}
DATA = [('synthetic', 'Synthetic'), ('gmsc', 'GMSC'), ('heloc', 'HELOC')]


def get(data, m, key, scale=1.0):
    v = R.get(data, {}).get(m)
    return np.nan if v is None or v.get(key) is None else v[key] * scale


def save(fig, name):
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, name + '.png'), dpi=200)
    fig.savefig(os.path.join(FIG, name + '.pdf'))
    plt.close(fig)
    print('  wrote', name)


# ---------- tables in the Milestone 1 format (markdown, ready to paste into slides / website) ----------
ROWS = [('Validity', 'validity', 100, '{:.1f}%'), ('Coverage', 'coverage', 100, '{:.1f}%'),
        ('Proximity (lower = closer)', 'proximity', 1, '{:.2f}'), ('Sparsity (features changed)', 'sparsity', 1, '{:.2f}'),
        ('Plausibility', 'plausibility', 100, '{:.1f}%'),
        ('Violations, TRUE equations', 'true_violation', 100, '{:.1f}%'),
        ('Violations, own score', 'dep_violation', 100, '{:.1f}%'),
        ('Violations, linear judge', 'cross_violation', 100, '{:.1f}%'),
        ('Erases past history', 'infeasible', 100, '{:.1f}%'), ('Effort (weighted distance)', 'effort', 1, '{:.2f}'),
        ('Search time (s/person)', 'time', 1, '{:.3f}')]
COLS = ['baseline', 'lin_filter', 'lin_rank', 'filter', 'rank', 'action', 'diverse', 'stab_filter', 'stab_rank',
        'dag_filter', 'dag_rank']
for data in list(R):
    cols = [c for c in COLS if c in R[data] and R[data][c] is not None]
    out = ['| Metric | ' + ' | '.join(LABEL[c] for c in cols) + ' |', '|---' * (len(cols) + 1) + '|']
    for name, key, sc, fmt in ROWS:
        vals = [get(data, c, key, sc) for c in cols]
        if all(np.isnan(v) for v in vals):
            continue
        out.append(f'| {name} | ' + ' | '.join('-' if np.isnan(v) else fmt.format(v) for v in vals) + ' |')
    open(os.path.join(FIG, f'table_{data}.md'), 'w').write('\n'.join(out) + '\n')
    print('  wrote table_' + data + '.md')

# ---------- 1. synthetic: realism vs closeness ----------
if 'synthetic' in R:
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    for m in ['baseline', 'lin_filter', 'lin_rank', 'dag_filter', 'stab_filter', 'filter', 'rank', 'action', 'diverse']:
        x, y = get('synthetic', m, 'proximity'), get('synthetic', m, 'true_violation', 100)
        if np.isnan(x) or np.isnan(y):
            continue
        ax.scatter(x, y, s=90, color=COLOR[m], edgecolor='black', lw=0.6, zorder=3, label=LABEL[m])
    ax.set_xlabel('Distance to the person (lower = smaller change)')
    ax.set_ylabel('Breaks the true rules (%)')
    ax.set_title('Synthetic data: realistic AND close is the goal (bottom left)')
    ax.set_ylim(bottom=0)
    ax.legend(fontsize=7.5, frameon=False, loc='best')
    save(fig, 'fig1_synthetic_tradeoff')

# ---------- 2. baseline vs filter vs rank on every dataset ----------
fig, axes = plt.subplots(1, 3, figsize=(12, 3.8))
ms = ['baseline', 'lin_filter', 'lin_rank', 'filter', 'rank']
for ax, (data, title) in zip(axes, DATA):
    if data not in R:
        ax.set_visible(False)
        continue
    if data == 'synthetic':
        vals = [get(data, m, 'true_violation', 100) for m in ms]
        ax.set_ylabel('Breaks the TRUE rules (%)')
    else:
        # one judge for everybody: the linear score (own score for linear methods, cross-judge for GAT methods)
        vals = [get(data, m, 'dep_violation' if m.startswith('lin_') else 'cross_violation', 100) for m in ms]
        if np.isnan(vals[0]):
            vals[0] = get(data, 'baseline', 'dep_violation', 100)
        ax.set_ylabel('Violations, linear judge (%)')
    b = ax.bar(range(len(ms)), vals, color=[COLOR[m] for m in ms], edgecolor='black', lw=0.5)
    ax.bar_label(b, fmt='%.0f', fontsize=8)
    ax.set_xticks(range(len(ms)), [LABEL[m].replace(' (', '\n(') for m in ms], fontsize=7, rotation=0)
    ax.set_title(title)
save(fig, 'fig2_baseline_filter_rank')

# ---------- 3. actionability ----------
fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
ms = ['baseline', 'filter', 'action', 'diverse']
w = 0.2
for j, m in enumerate(ms):
    x = np.arange(len(DATA)) + (j - 1.5) * w
    axes[0].bar(x, [get(d, m, 'infeasible', 100) for d, _ in DATA], w, color=COLOR[m], edgecolor='black', lw=0.5,
                label=LABEL[m])
    axes[1].bar(x, [get(d, m, 'coverage', 100) for d, _ in DATA], w, color=COLOR[m], edgecolor='black', lw=0.5)
for ax, t in zip(axes, ('Suggestions that erase past history (%)', 'People who get a suggestion (%)')):
    ax.set_xticks(range(len(DATA)), [t2 for _, t2 in DATA])
    ax.set_title(t)
axes[0].legend(fontsize=7.5, frameon=False)
save(fig, 'fig3_actionability')

# ---------- 4. diversity ----------
fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
for j, m in enumerate(['topk', 'diverse']):
    x = np.arange(len(DATA)) + (j - 0.5) * 0.35
    axes[0].bar(x, [get(d, m, 'div_pairwise') for d, _ in DATA], 0.35, color=COLOR[m], edgecolor='black', lw=0.5,
                label=LABEL[m])
    axes[1].bar(x, [get(d, m, 'div_sets') for d, _ in DATA], 0.35, color=COLOR[m], edgecolor='black', lw=0.5)
for ax, t in zip(axes, ('How far apart the 3 options are', 'Different plans among the 3 (max 3)')):
    ax.set_xticks(range(len(DATA)), [t2 for _, t2 in DATA])
    ax.set_title(t)
axes[1].set_ylim(0, 3.2)
axes[0].legend(fontsize=8, frameon=False)
save(fig, 'fig4_diversity')

# ---------- 5. graph uncertainty ----------
if 'synthetic' in R:
    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    groups = [('filter', ['dag_filter', 'stab_filter', 'filter']), ('rank', ['dag_rank', 'stab_rank', 'rank'])]
    for g, (gname, ms) in enumerate(groups):
        for j, m in enumerate(ms):
            v = get('synthetic', m, 'true_violation', 100)
            b = ax.bar(g + (j - 1) * 0.26, v, 0.26, color=COLOR[m], edgecolor='black', lw=0.5,
                       label=('One DAG-GNN graph', 'Stable graphs (bootstrap)', 'Full graph')[j] if g == 0 else None)
            if not np.isnan(v):
                ax.bar_label(b, fmt='%.0f', fontsize=8)
    ax.set_xticks([0, 1], ['Filter', 'Rank'])
    ax.set_ylabel('Breaks the TRUE rules (%)')
    ax.set_title('Graph uncertainty: which graph should the GAT use?')
    ax.legend(fontsize=8, frameon=False)
    save(fig, 'fig5_graph_uncertainty')

# ---------- 6. R^2 of the predictors (results_m2_gnn*\gat_*.txt, fixed GAT) ----------
r2 = {'Synthetic': (0.709, 0.673, 0.740), 'GMSC': (0.396, 0.439, 0.518), 'HELOC': (0.653, 0.500, 0.690)}
fig, ax = plt.subplots(figsize=(6.4, 3.6))
for j, (lab, col) in enumerate((('Linear regression', '#c7b3e5'), ('GAT, DAG-GNN graph', '#9a82c4'),
                                ('GAT, full graph', '#5b3f8c'))):
    b = ax.bar(np.arange(3) + (j - 1) * 0.27, [v[j] for v in r2.values()], 0.27, color=col, edgecolor='black', lw=0.5,
               label=lab)
    ax.bar_label(b, fmt='%.2f', fontsize=8)
ax.set_xticks(range(3), list(r2))
ax.set_ylabel('R² on test rows (1 = perfect)')
ax.set_ylim(0, 0.9)
ax.legend(fontsize=8, frameon=False, ncol=3, loc='upper center')
ax.set_title('How well each model predicts a feature from the others')
save(fig, 'fig6_r2')

# ---------- 7. neural-network classifier ----------
if 'synthetic_mlp' in R:
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    ms = ['baseline', 'filter', 'rank', 'action']
    for j, (data, lab) in enumerate((('synthetic', 'Logistic regression'), ('synthetic_mlp', 'Neural network (MLP)'))):
        b = ax.bar(np.arange(len(ms)) + (j - 0.5) * 0.35, [get(data, m, 'true_violation', 100) for m in ms], 0.35,
                   color=('#c7b3e5', '#5b3f8c')[j], edgecolor='black', lw=0.5, label=lab)
        ax.bar_label(b, fmt='%.0f', fontsize=8)
    ax.set_xticks(range(len(ms)), [LABEL[m] for m in ms], fontsize=8)
    ax.set_ylabel('Breaks the TRUE rules (%)')
    ax.set_title('Same pipeline, two classifiers (synthetic data)')
    ax.legend(fontsize=8, frameon=False)
    save(fig, 'fig7_classifiers')
print('all figures in', FIG)
