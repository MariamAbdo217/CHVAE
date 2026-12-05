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

# ---------- look: one palette for every figure (matches the purple slides) ----------
# Palette 1 (lavender and teal) + palette 3 (navy and peach). Same method = same colour in every figure.
INK, MUTED, GRID = '#1E2F54', '#5B6B86', '#E6E1EE'
TRANSPARENT = False        # True = transparent PNGs (they take the colour of the slide behind them)
plt.rcParams.update({
    'font.family': 'sans-serif',
    'font.sans-serif': ['Segoe UI', 'Inter', 'Poppins', 'Helvetica Neue', 'Arial', 'DejaVu Sans'],
    'font.size': 10.5, 'text.color': INK, 'axes.labelcolor': INK, 'xtick.color': MUTED, 'ytick.color': MUTED,
    'axes.edgecolor': GRID, 'axes.titlesize': 12, 'axes.titleweight': 'bold', 'axes.titlelocation': 'left',
    'axes.titlepad': 12, 'axes.spines.top': False, 'axes.spines.right': False, 'axes.spines.left': False,
    'axes.axisbelow': True, 'axes.grid': True, 'axes.grid.axis': 'y', 'grid.color': GRID, 'grid.linewidth': 0.8,
    'xtick.major.size': 0, 'ytick.major.size': 0, 'legend.frameon': False,
    'figure.facecolor': 'white', 'axes.facecolor': 'white', 'savefig.facecolor': 'white'})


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
COLOR = {'baseline': '#6E98A3', 'lin_filter': '#98BAC3', 'lin_rank': '#B8D8DC', 'filter': '#7B6B9B',
         'rank': '#B9A8DE', 'action': '#1E2F54', 'topk': '#A8B5D3', 'diverse': '#F2B3A0',
         'dag_filter': '#43606F', 'dag_rank': '#7C97A3', 'stab_filter': '#476A96', 'stab_rank': '#A8B5D3'}
DATA = [('synthetic', 'Synthetic'), ('gmsc', 'GMSC'), ('heloc', 'HELOC')]


def get(data, m, key, scale=1.0):
    v = R.get(data, {}).get(m)
    return np.nan if v is None or v.get(key) is None else v[key] * scale


def save(fig, name, rect=(0, 0, 1, 1)):
    fig.tight_layout(rect=rect)
    fig.savefig(os.path.join(FIG, name + '.png'), dpi=200, transparent=TRANSPARENT)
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
JUDGE_KEYS = ('true_violation', 'dep_violation', 'cross_violation')
COLS = ['baseline', 'lin_filter', 'lin_rank', 'filter', 'rank', 'action', 'diverse', 'stab_filter', 'stab_rank',
        'dag_filter', 'dag_rank']
for data in list(R):
    cols = [c for c in COLS if c in R[data] and R[data][c] is not None]
    out = ['| Metric | ' + ' | '.join(LABEL[c] for c in cols) + ' |', '|---' * (len(cols) + 1) + '|']
    for name, key, sc, fmt in ROWS:
        if key in JUDGE_KEYS and not data.startswith('synthetic'):
            continue          # real data has no true rules: no rule-violation rows
        vals = [get(data, c, key, sc) for c in cols]
        if all(np.isnan(v) for v in vals):
            continue
        out.append(f'| {name} | ' + ' | '.join('-' if np.isnan(v) else fmt.format(v) for v in vals) + ' |')
    open(os.path.join(FIG, f'table_{data}.md'), 'w').write('\n'.join(out) + '\n')
    print('  wrote table_' + data + '.md')

# ---------- 1. synthetic: realism vs closeness ----------
if 'synthetic' in R:
    fig, ax = plt.subplots(figsize=(9.2, 4.4))
    ax.grid(axis='x')
    for m in ['baseline', 'lin_filter', 'lin_rank', 'dag_filter', 'stab_filter', 'filter', 'rank', 'action', 'diverse']:
        x, y = get('synthetic', m, 'proximity'), get('synthetic', m, 'true_violation', 100)
        if np.isnan(x) or np.isnan(y):
            continue
        ax.scatter(x, y, s=90, color=COLOR[m], edgecolor='none', zorder=3, label=LABEL[m])
    ax.set_xlabel('Distance to the person (lower = smaller change)')
    ax.set_ylabel('Breaks the true rules (%)')
    ax.set_title('Synthetic data: realistic AND close is the goal (bottom left)')
    ax.set_ylim(bottom=0)
    ax.legend(fontsize=8.5, loc='center left', bbox_to_anchor=(1.02, 0.5))
    save(fig, 'fig1_synthetic_tradeoff')

# ---------- 2. baseline vs filter vs rank (synthetic data: the only place where the true rules are known) ----------
if 'synthetic' in R:
    fig, ax = plt.subplots(figsize=(7.2, 3.8))
    ms = ['baseline', 'lin_filter', 'lin_rank', 'filter', 'rank']
    vals = [get('synthetic', m, 'true_violation', 100) for m in ms]
    b = ax.bar(range(len(ms)), vals, color=[COLOR[m] for m in ms], edgecolor='none')
    ax.bar_label(b, fmt='%.0f%%', fontsize=9)
    ax.set_xticks(range(len(ms)), [LABEL[m].replace(' (', '\n(') for m in ms], fontsize=8)
    ax.set_ylabel('Breaks the TRUE rules (%)')
    ax.set_title('Synthetic data: baseline vs filter vs rank (lower is better)')
    save(fig, 'fig2_baseline_filter_rank')

# ---------- 3. actionability ----------
fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
ms = ['baseline', 'filter', 'action', 'diverse']
w = 0.2
for j, m in enumerate(ms):
    x = np.arange(len(DATA)) + (j - 1.5) * w
    b0 = axes[0].bar(x, [get(d, m, 'infeasible', 100) for d, _ in DATA], w, color=COLOR[m], edgecolor='none',
                     label=LABEL[m])
    b1 = axes[1].bar(x, [get(d, m, 'coverage', 100) for d, _ in DATA], w, color=COLOR[m], edgecolor='none')
    axes[0].bar_label(b0, fmt='%.0f%%', fontsize=7, padding=2, color=INK)     # shows the 0% bars too
    axes[1].bar_label(b1, fmt='%.0f%%', fontsize=7, padding=2, color=INK)
for ax, t in zip(axes, ('Suggestions that erase past history (%)', 'People who get a suggestion (%)')):
    ax.set_xticks(range(len(DATA)), [t2 for _, t2 in DATA])
    ax.set_title(t)
for ax in axes:
    ax.set_ylim(0, 112)
fig.legend(*axes[0].get_legend_handles_labels(), loc='lower center', ncol=4, fontsize=9, bbox_to_anchor=(0.5, 0.0))
save(fig, 'fig3_actionability', rect=(0, 0.07, 1, 1))

# ---------- 4. diversity ----------
fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
for j, m in enumerate(['topk', 'diverse']):
    x = np.arange(len(DATA)) + (j - 0.5) * 0.35
    axes[0].bar(x, [get(d, m, 'div_pairwise') for d, _ in DATA], 0.35, color=COLOR[m], edgecolor='none',
                label=LABEL[m])
    axes[1].bar(x, [get(d, m, 'div_sets') for d, _ in DATA], 0.35, color=COLOR[m], edgecolor='none')
for ax, t in zip(axes, ('How far apart the 3 options are', 'Different plans among the 3 (max 3)')):
    ax.set_xticks(range(len(DATA)), [t2 for _, t2 in DATA])
    ax.set_title(t)
axes[1].set_ylim(0, 3.2)
axes[0].legend(fontsize=8, frameon=False)
save(fig, 'fig4_diversity')

# ---------- 5. graph uncertainty ----------
if 'synthetic' in R:
    fig, ax = plt.subplots(figsize=(8.2, 3.8))
    groups = [('filter', ['dag_filter', 'stab_filter', 'filter']), ('rank', ['dag_rank', 'stab_rank', 'rank'])]
    for g, (gname, ms) in enumerate(groups):
        for j, m in enumerate(ms):
            v = get('synthetic', m, 'true_violation', 100)
            b = ax.bar(g + (j - 1) * 0.26, v, 0.26, color=('#98BAC3', '#476A96', '#7B6B9B')[j], edgecolor='none',
                       label=('One DAG-GNN graph', 'Stable graphs (bootstrap)', 'Full graph')[j] if g == 0 else None)
            if not np.isnan(v):
                ax.bar_label(b, fmt='%.0f', fontsize=8)
    ax.set_xticks([0, 1], ['Filter', 'Rank'])
    ax.set_ylabel('Breaks the TRUE rules (%)')
    ax.set_title('Graph uncertainty: which graph should the GAT use?')
    ax.legend(fontsize=9, loc='upper left', bbox_to_anchor=(1.02, 1))
    save(fig, 'fig5_graph_uncertainty')

# ---------- 6. R^2 of the predictors (results_m2_gnn*\gat_*.txt, fixed GAT) ----------
r2 = {'Synthetic': (0.709, 0.673, 0.740), 'GMSC': (0.396, 0.439, 0.518), 'HELOC': (0.653, 0.500, 0.690)}
fig, ax = plt.subplots(figsize=(6.4, 3.6))
for j, (lab, col) in enumerate((('Linear regression', '#B8D8DC'), ('GAT, DAG-GNN graph', '#B9A8DE'),
                                ('GAT, full graph', '#7B6B9B'))):
    b = ax.bar(np.arange(3) + (j - 1) * 0.27, [v[j] for v in r2.values()], 0.27, color=col, edgecolor='none',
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
                   color=('#B9A8DE', '#7B6B9B')[j], edgecolor='none', label=lab)
        ax.bar_label(b, fmt='%.0f', fontsize=8)
    ax.set_xticks(range(len(ms)), [LABEL[m] for m in ms], fontsize=8)
    ax.set_ylabel('Breaks the TRUE rules (%)')
    ax.set_title('Same pipeline, two classifiers (synthetic data)')
    ax.legend(fontsize=8, frameon=False)
    save(fig, 'fig7_classifiers')
print('all figures in', FIG)


# =====================================================================================
# SUMMARY: every method on every dataset in one picture
# =====================================================================================
SUM_METHODS = ['baseline', 'lin_filter', 'lin_rank', 'filter', 'rank', 'stab_filter', 'stab_rank', 'action',
               'diverse']


def violation(data, m):
    # One judge per dataset, the same for every method:
    #   synthetic -> the TRUE equations;  GMSC / HELOC -> nothing (we do not know their true rules)
    if data == 'synthetic':
        return get(data, m, 'true_violation', 100)
    return np.nan          # real data: no true rules, so no violation number


METRICS = [('Violations %', lambda d, m: violation(d, m), 'low'),
           ('Distance', lambda d, m: get(d, m, 'proximity'), 'low'),
           ('Changes', lambda d, m: get(d, m, 'sparsity'), 'low'),
           ('Erases history %', lambda d, m: get(d, m, 'infeasible', 100), 'low'),
           ('Coverage %', lambda d, m: get(d, m, 'coverage', 100), 'high'),
           ('Inside range %', lambda d, m: get(d, m, 'plausibility', 100), 'high')]

datasets = [(d, t) for d, t in DATA if d in R]
if datasets:
    rows = [m for m in SUM_METHODS if any(m in R[d] for d, _ in datasets)]
    cols = [(d, t, name, fn, better) for d, t in datasets for name, fn, better in METRICS
            if not (name.startswith('Violations') and d != 'synthetic')]
    val = np.array([[fn(d, m) for d, _, _, fn, _ in cols] for m in rows])
    # colour per column: 0 = worst (red), 1 = best (green), grey = not measured
    col = np.full(val.shape, np.nan)
    for j, (_, _, _, _, better) in enumerate(cols):
        v = val[:, j]
        ok = ~np.isnan(v)
        if ok.sum() >= 2 and np.nanmax(v) > np.nanmin(v):
            s = (v - np.nanmin(v)) / (np.nanmax(v) - np.nanmin(v))
            col[:, j] = 1 - s if better == 'low' else s
        elif ok.any():
            col[ok, j] = 0.5
    fig, ax = plt.subplots(figsize=(1.0 * len(cols) + 3.2, 0.55 * len(rows) + 1.8))
    from matplotlib.colors import LinearSegmentedColormap
    cmap = LinearSegmentedColormap.from_list('pp', ['#FAD4C8', '#F6F1F8', '#9B87C9']).copy()
    cmap.set_bad('#F2F0F5')
    ax.grid(False)
    ax.imshow(np.ma.masked_invalid(col), cmap=cmap, vmin=0, vmax=1, aspect='auto')
    for i in range(len(rows)):
        for j, (_, _, name, _, _) in enumerate(cols):
            v = val[i, j]
            txt = '–' if np.isnan(v) else (f'{v:.0f}' if '%' in name else f'{v:.2f}')
            ax.text(j, i, txt, ha='center', va='center', fontsize=8)
    ax.set_yticks(range(len(rows)), [LABEL[m] for m in rows], fontsize=9)
    ax.set_xticks(range(len(cols)), [c[2] for c in cols], rotation=45, ha='right', fontsize=8)
    for k, (d, t) in enumerate(datasets):            # dataset names above each block of columns
        idx = [j for j, c in enumerate(cols) if c[0] == d]
        ax.text(np.mean(idx), -0.9, t, ha='center', va='bottom', fontsize=11, fontweight='bold')
        if k:
            ax.axvline(idx[0] - 0.5, color='white', lw=4)
    ax.set_ylim(len(rows) - 0.5, -1.4)
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_title('Summary: every method on every dataset (purple = best in its column, peach = worst)', pad=22)
    fig.text(0.01, 0.005, 'Violations are shown for the synthetic data only (true equations). GMSC and HELOC have no '
             'known true rules. Distance = standardized L1. Changes = features changed. Inside range = all features '
             'inside the training range.', fontsize=7)
    save(fig, 'fig0_summary_heatmap')

    # ---- summary bars: rule violations of every method (synthetic data, true equations) ----
    if 'synthetic' in R:
        ms_s = [m for m in rows if m in R['synthetic']]
        fig, ax = plt.subplots(figsize=(9, 3.9))
        b = ax.bar(range(len(ms_s)), [violation('synthetic', m) for m in ms_s], 0.7,
                   color=[COLOR[m] for m in ms_s], edgecolor='none')
        ax.bar_label(b, fmt='%.0f%%', fontsize=8)
        ax.set_xticks(range(len(ms_s)), [LABEL[m].replace(' + ', ' +\n').replace(', ', ',\n') for m in ms_s],
                      fontsize=7)
        ax.set_ylabel('Breaks the TRUE rules (%)')
        ax.set_title('Synthetic data: how often each method breaks the true rules (lower is better)')
        save(fig, 'fig0_summary_violations')

    # ---- one summary picture per dataset: all methods, 4 key metrics ----
    PANELS = [('Breaks the true rules (%)', lambda d, m: violation(d, m)),
              ('Distance to the person', lambda d, m: get(d, m, 'proximity')),
              ('Features changed', lambda d, m: get(d, m, 'sparsity')),
              ('Erases past history (%)', lambda d, m: get(d, m, 'infeasible', 100)),
              ('Inside training range (%)', lambda d, m: get(d, m, 'plausibility', 100))]
    for d, t in datasets:
        ms = [m for m in rows if m in R[d]]
        panels = [p for p in PANELS if d == 'synthetic' or not p[0].startswith('Breaks')]
        fig, axes = plt.subplots(1, len(panels), figsize=(3.75 * len(panels), 3.9), sharey=False)
        for ax, (title, fn) in zip(axes, panels):
            v = [fn(d, m) for m in ms]
            b = ax.barh(range(len(ms)), v, color=[COLOR[m] for m in ms], edgecolor='none')
            ax.bar_label(b, fmt='%.1f' if 'Distance' in title or 'changed' in title else '%.0f', fontsize=7.5,
                         padding=2)
            ax.set_title(title, fontsize=10)
            ax.invert_yaxis()
            ax.grid(axis='y', visible=False)
            ax.grid(axis='x')
            ax.set_yticks(range(len(ms)), [LABEL[m] for m in ms] if ax is axes[0] else [''] * len(ms), fontsize=8.5)
            ax.margins(x=0.18)
        note = ('lower is better, except inside-range where higher is better' if d == 'synthetic' else
                'no true rules are known for this dataset, so no rule-violation result is shown')
        fig.suptitle(f'{t}: all methods side by side ({note})', fontsize=11)
        save(fig, f'fig0_summary_{d}')

# =====================================================================================
# MAIN RESULT: mean of 3 seeds (619 in results_final, 1 and 2 in results_seeds) with every seed as a dot
# =====================================================================================
SEED_DIRS = [RES, os.path.join('results_seeds', 'seed1'), os.path.join('results_seeds', 'seed2')]
S3 = {}                                     # data -> method -> key -> list of values, one per seed
KEYS3 = ('true_violation', 'coverage', 'proximity', 'sparsity', 'plausibility')
for root in SEED_DIRS:
    for d, _ in DATA:
        f = os.path.join(root, d, f'{d}_gat_full_summary.json')
        if not os.path.exists(f):
            continue
        meth = json.load(open(f))['methods']
        for m in ('baseline', 'filter', 'rank', 'action'):
            v = meth.get(m)
            if v is None:
                continue
            for k in KEYS3:
                if v.get(k) is not None:
                    S3.setdefault(d, {}).setdefault(m, {}).setdefault(k, []).append(v[k])

M3 = ['baseline', 'filter', 'rank', 'action']
N3 = ['Baseline', 'GAT filter', 'GAT rank', 'Filter +\nactionability']


def bars_with_dots(ax, d, key, scale=1.0, fmt='{:.0f}%'):
    top = 0
    for i, m in enumerate(M3):
        v = np.array(S3.get(d, {}).get(m, {}).get(key, [np.nan])) * scale
        ax.bar(i, np.nanmean(v), 0.62, color=COLOR[m])
        ax.scatter(np.full(len(v), i), v, s=22, color='white', edgecolor=INK, lw=0.9, zorder=4)
        top = max(top, np.nanmax(v))
    for i, m in enumerate(M3):
        v = np.array(S3.get(d, {}).get(m, {}).get(key, [np.nan])) * scale
        ax.text(i, max(np.nanmax(v), np.nanmean(v)) + top * 0.04, fmt.format(np.nanmean(v)), ha='center',
                fontsize=9.5, fontweight='bold')
    ax.set_xticks(range(len(M3)), N3, fontsize=8.5)
    ax.set_ylim(0, top * 1.18)


# ---- synthetic: the only dataset with known true rules ----
if 'synthetic' in S3:
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    bars_with_dots(ax, 'synthetic', 'true_violation', 100)
    ax.set_ylabel('Suggestions that break the true rules (%)')
    ax.set_title('Synthetic data (true equations)')
    fig.text(0.01, 0.005, 'Bars = mean of 3 seeds (619, 1, 2), dots = single seeds. Lower is better.', fontsize=8,
             color=MUTED)
    save(fig, 'fig8_three_seeds', rect=(0, 0.03, 1, 1))

# ---- GMSC and HELOC: numbers that need no judge (no true rules are known for these data) ----
real = [(d, t) for d, t in DATA if d != 'synthetic' and d in S3]
if real:
    PAN = [('People who get a suggestion (%)', 'coverage', 100, '{:.0f}%'),
           ('Distance to the person (lower = closer)', 'proximity', 1, '{:.1f}'),
           ('Features changed', 'sparsity', 1, '{:.1f}'),
           ('Suggestions inside the training range (%)', 'plausibility', 100, '{:.0f}%')]
    fig, axes = plt.subplots(len(real), 4, figsize=(15, 3.6 * len(real)), squeeze=False)
    for r, (d, t) in enumerate(real):
        for c, (title, key, sc, fm) in enumerate(PAN):
            ax = axes[r][c]
            bars_with_dots(ax, d, key, sc, fm)
            ax.set_title(f'{t}: {title}', fontsize=10)
    fig.text(0.01, 0.005, 'Bars = mean of 3 seeds (619, 1, 2), dots = single seeds. No true rules are known for GMSC '
             'and HELOC, so we report no rule-violation result for them.', fontsize=8, color=MUTED)
    save(fig, 'fig9_real_data_no_judge', rect=(0, 0.03, 1, 1))