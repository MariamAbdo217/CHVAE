import argparse
import glob
import os
import time
import warnings

import numpy as np
import tensorflow as tf

import Helpers
import Evaluation
import Sampling
from CCHVAE import CCHVAE
from Dependency import DependencyScorer, fit_gat, GatScorer
import DagGnn
import Dagma


def get_args():
    p = argparse.ArgumentParser(description='C-CHVAE baseline on Give Me Some Credit',
                                formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument('--data_dir', default='../data/givme/')
    p.add_argument('--epochs', type=int, default=5)
    p.add_argument('--test_size', type=float, default=0.1, help='share of rows used as test set')
    p.add_argument('--batch_size', type=int, default=100)
    p.add_argument('--z_dim', type=int, default=2)
    p.add_argument('--s_dim', type=int, default=3)
    p.add_argument('--y_dim', type=int, default=5)
    p.add_argument('--learning_rate', type=float, default=1e-3)
    p.add_argument('--k', type=int, default=1, help='counterfactuals per test point')
    p.add_argument('--degree_active', type=float, default=1, help='1 = search in all latent dimensions')
    p.add_argument('--search_samples', type=int, default=1000)
    p.add_argument('--step_size', type=float, default=0.5)
    p.add_argument('--max_step', type=int, default=500)
    p.add_argument('--normalization', type=int, default=0,
                   help='1 = standardize features before the VAE (breaks log(1+x) for pos/count data)')
    p.add_argument('--seed', type=int, default=619)
    p.add_argument('--out_dir', default='.')
    p.add_argument('--sparsity_tol', type=float, default=0.05,
                   help='continuous feature counts as changed if it moves more than this * training std')
    p.add_argument('--methods', default='baseline',
                   help='comma list of: baseline, filter, rank (filter/rank use the DirectLiNGAM graph)')
    p.add_argument('--dep_quantile', type=float, default=0.95,
                   help='filter pass line: share of real validation people that pass')
    p.add_argument('--dep_weight', type=float, default=1.0,
                   help='rank: cost = standardized L1 distance + dep_weight * dependency score')
    p.add_argument('--val_share', type=float, default=0.1,
                   help='share of training rows held out from the graph to set the pass line')
    # ---- Milestone 2 ----
    p.add_argument('--data', default='gmsc', choices=['gmsc', 'synthetic', 'heloc'],
                   help='gmsc = Give Me Some Credit; synthetic = synthetic data with known true equations; '
                        'heloc = HELOC (use --data_dir ../data/heloc/)')
    p.add_argument('--syn_csv', default='../data/synthetic_data/synthetic_credit_realistic.csv')
    p.add_argument('--dep_model', default='linear_lingam', choices=['linear_lingam', 'daggnn_gat', 'dagma_gat', 'dagma_mixed_gat', 'gat_full'],
                   help='linear_lingam = Milestone 1 score; daggnn_gat = GAT on the DAG-GNN graph; '
                        'dagma_gat = GAT on the DAGMA graph (squared error); dagma_mixed_gat = same, Poisson/binary loss for count/binary columns; gat_full = GAT on the fully connected graph')
    p.add_argument('--daggnn_threshold', type=float, default=0.2, help='DAG-GNN arrow threshold')
    p.add_argument('--dagma_threshold', type=float, default=0.3, help='DAGMA arrow threshold')
    p.add_argument('--gat_agg', default='max', choices=['max', 'sum'],
                   help='GAT score of a person: max or sum over features')
    return p.parse_args()


DEP_MODES = {'baseline': 'none', 'filter': 'filter', 'rank': 'rank'}


# -----------------------------------------------------------------------------------#
# Extra evaluation metrics (only compare original points, counterfactuals and training data)
# -----------------------------------------------------------------------------------#

DISCRETE = ('count', 'ordinal', 'cat')

# Readable names of the 8 free GMSC features (same order as give_me_x.csv)
FREE_NAMES = ['RevolvingUtilizationOfUnsecuredLines', 'NumberOfTime30-59DaysPastDueNotWorse', 'DebtRatio',
              'MonthlyIncome', 'NumberOfOpenCreditLinesAndLoans', 'NumberOfTimes90DaysLate',
              'NumberRealEstateLoansOrLines', 'NumberOfTime60-89DaysPastDueNotWorse']

# Synthetic data: the same 8 free features in the SAME order and with the same types as GMSC
SYN_FREE = ['revolving_utilization', 'times_late_30_59', 'debt_ratio', 'monthly_income',
            'open_credit_lines', 'times_late_90', 'real_estate_loans', 'times_late_60_89']
SYN_COND = ['age', 'num_dependents']
GMSC_TYPES = ['pos', 'count', 'pos', 'pos', 'count', 'count', 'count', 'count']


# -----------------------------------------------------------------------------------#
# Milestone 2 helpers
# -----------------------------------------------------------------------------------#

def load_synthetic(csv_path):
    # Reads the realistic synthetic CSV and returns the same pieces read_data gives for GMSC:
    # free features, their types, conditioning features, their types, the label (1 = default = reject)
    with open(csv_path) as f:
        header = f.readline().strip().split(',')
    raw = np.loadtxt(csv_path, delimiter=',', skiprows=1)
    col = {name: raw[:, k] for k, name in enumerate(header)}
    free = np.c_[[col[c] for c in SYN_FREE]].T
    for j, t in enumerate(GMSC_TYPES):           # same rule as GMSC: pos features must be > 0
        if t == 'pos':
            free[:, j] = np.clip(free[:, j], 1e-4, None)
    cond = np.c_[[col[c] for c in SYN_COND]].T
    types = [{'type': t, 'dim': '1'} for t in GMSC_TYPES]
    types_c = [{'type': 'count', 'dim': '1'} for _ in SYN_COND]
    return free, types, cond, types_c, col['default'].reshape(-1, 1)


def true_judge(csv_path):
    # The TRUE dependency score of the synthetic data (synthetic_credit.dependency_violation):
    # |actual - value the true equation expects| / noise std, max over features.
    # It uses the real equations, so it is independent of every method we compare.
    import sys
    import pandas as pd
    sys.path.insert(0, os.path.dirname(os.path.abspath(csv_path)))
    from synthetic_credit import dependency_violation

    def score(cond, free):
        df = pd.DataFrame(np.c_[cond, free], columns=SYN_COND + SYN_FREE)
        return dependency_violation(df)['max_score'].values
    return score


def build_scorer(args, train_cond, train_free, val_cond, val_free, all_names, log=print):
    # Builds the dependency scorer the filter/rank use. Every scorer has .score(cond, free) and .threshold.
    # Returns the scorer and some report lines describing it.
    n_c = train_cond.shape[1]
    if args.dep_model == 'linear_lingam':
        # Milestone 1, unchanged
        scorer = DependencyScorer(train_cond, train_free, val_cond, val_free, args.dep_quantile)
        lines = ['DEPENDENCY MODEL: linear_lingam (DirectLiNGAM on log(1+x) features; age and dependents forced first)',
                 '  causal order: ' + ' -> '.join(all_names[i] for i in scorer.lingam.causal_order_),
                 '  arrows (parent -> child, weight on the log scale):'] + ['    ' + e for e in scorer.edges(all_names)]
        return scorer, lines

    # GAT models: same scoring space as DagGnn.py (slog, then the fit rows' mean/std)
    X_fit, mean, std = DagGnn.prepare(train_cond, train_free)
    X_val, _, _ = DagGnn.prepare(val_cond, val_free, mean, std)
    d = X_fit.shape[1]
    lines = []
    if args.dep_model == 'daggnn_gat':
        allowed = np.ones((d, d))
        allowed[:, :n_c] = 0                       # nothing can cause age / dependents
        log('[*] learning the DAG-GNN graph ...')
        A = DagGnn.learn_dag_gnn(X_fit, allowed=allowed, seed=args.seed, log=lambda s: None)
        B = DagGnn.binarize(A, args.daggnn_threshold)
        lines += [f'DEPENDENCY MODEL: daggnn_gat (GAT on the DAG-GNN graph, threshold {args.daggnn_threshold}, '
                  f'{int(B.sum())} arrows)'] + ['    ' + e for e in DagGnn.edge_list(B, all_names, A)]
    elif args.dep_model in ('dagma_gat', 'dagma_mixed_gat'):
        allowed = np.ones((d, d))
        allowed[:, :n_c] = 0                       # nothing can cause age / dependents
        log('[*] learning the DAGMA graph ...')
        if args.dep_model == 'dagma_mixed_gat':
            raw_fit = np.c_[train_cond, train_free]             # untransformed values, same column order as X_fit
            kinds = Dagma.column_kinds(raw_fit)
            log('[*] DAGMA column losses: ' + ', '.join(f'{n}:{k}' for n, k in zip(all_names, kinds)))
            A = Dagma.learn_dagma(X_fit, allowed=allowed, seed=args.seed, log=lambda s: None, kinds=kinds, raw=raw_fit)
        else:
            A = Dagma.learn_dagma(X_fit, allowed=allowed, seed=args.seed, log=lambda s: None)
        B = DagGnn.binarize(A, args.dagma_threshold)
        lines += [f'DEPENDENCY MODEL: {args.dep_model} (GAT on the DAGMA graph, threshold {args.dagma_threshold}, '
                  f'{int(B.sum())} arrows)'] + ['    ' + e for e in DagGnn.edge_list(B, all_names, A)]
    else:
        B = (np.ones((d, d)) - np.eye(d)).astype(int)
        B[:, :n_c] = 0                             # every feature may use every other one, except to predict age / dependents
        lines += [f'DEPENDENCY MODEL: gat_full (GAT on the fully connected graph, {int(B.sum())} arrows)']
    M = DagGnn.parent_mask(B)                      # M[i, j] = 1 if j is a parent of i
    targets = np.arange(d) >= n_c                  # only the free features are predicted and scored
    log('[*] training the GAT ...')
    gat = fit_gat(X_fit, X_val, M, targets, seed=args.seed, log=lambda s: None)
    scorer = GatScorer(gat, mean, std, mode=args.gat_agg)
    scorer.calibrate(X_val, quantile=args.dep_quantile)
    unscored = [all_names[i] for i in range(n_c, d) if M[i].sum() == 0]
    lines.append(f'  score of a person = {args.gat_agg} over features of |x - GAT guess| / sigma')
    lines.append(f'  features never scored (no parents): {", ".join(unscored) if unscored else "none"}')
    return scorer, lines


def sparsity_changed(orig_free, cf_free, types, train_free, tol):
    # True where a free feature was changed.
    # Discrete features: any change. Continuous: change bigger than tol * training std.
    diff = np.abs(cf_free - orig_free)
    std = train_free.std(0)
    thr = np.array([0.0 if t['type'] in DISCRETE else tol * s for t, s in zip(types, std)])
    return diff > thr


def plausibility_ok(cf_free, types, train_free):
    # True where a value is inside the training range [min, max] (and whole, for counts)
    inside = (cf_free >= train_free.min(0)) & (cf_free <= train_free.max(0))
    whole = np.array([[t['type'] not in DISCRETE or v == np.round(v) for t, v in zip(types, row)]
                      for row in cf_free])
    return inside & whole


def evaluate(cf, info, clf, out, types_dict, n_c, k, sparsity_tol, scorer=None, judge=None, judge_line=None):
    # All metrics for one set of counterfactuals (cf: points x k x features, NaN = not found)
    originals = out['test_counter'][0]                 # [conditioning, free], same order as cf
    n_points = originals.shape[0]
    first_cf = cf[:, 0, :]                             # best (first) counterfactual per point
    has_cf = ~np.isnan(first_cf).any(axis=1)

    # valid = the classifier really predicts the desired class 0 for the counterfactual
    valid = np.zeros((n_points, k), dtype=bool)
    for j in range(k):
        rows = ~np.isnan(cf[:, j, :]).any(axis=1)
        if rows.any():
            valid[rows, j] = clf.predict(cf[rows, j, :]) == 0
    m = {'n_points': n_points, 'n_found': int(has_cf.sum()), 'valid': valid,
         'validity_all': valid[:, 0].mean() if n_points else float('nan'),
         'validity_found': valid[has_cf, 0].mean() if has_cf.any() else float('nan'),
         'coverage': valid.any(axis=1).mean() if n_points else float('nan'),
         'gave_up': int((~info['found']).sum()), 'steps': info['steps'].mean(),
         'time_mean': info['time'].mean(), 'time_median': np.median(info['time']), 'time_max': info['time'].max(),
         'n_approved': info['n_approved'], 'n_kept': info['n_kept']}

    # distances of the valid first counterfactuals to the original point
    ok = valid[:, 0]
    m['ok'] = ok
    if ok.any():
        diff = first_cf[ok] - originals[ok]
        m['l1'], m['l2'] = np.abs(diff).sum(1), np.sqrt((diff ** 2).sum(1))
        _, scaler = Helpers.standardize(out['test_counter'][1])          # same scaler as in the search
        m['l1_std'] = np.abs(scaler.transform(first_cf[ok, n_c:]) - scaler.transform(originals[ok, n_c:])).sum(1)

        # Sparsity and plausibility (free features only; conditioning never changes)
        train_free = out['training'][1]
        orig_free, cf_free = originals[ok, n_c:], first_cf[ok, n_c:]
        m['changed'] = sparsity_changed(orig_free, cf_free, types_dict, train_free, sparsity_tol)
        m['changed_exact'] = cf_free != orig_free
        m['plaus'] = plausibility_ok(cf_free, types_dict, train_free)

        # Dependency consistency with the learned DirectLiNGAM graph
        if scorer is not None:
            m['dep_score'] = scorer.score(originals[ok, :n_c], cf_free)
            m['dep_pass'] = m['dep_score'] <= scorer.threshold

        # Synthetic data only: the TRUE score, from the real equations (independent of every method)
        if judge is not None:
            m['true_score'] = judge(originals[ok, :n_c], cf_free)
            m['true_pass'] = m['true_score'] <= judge_line
    return m


def method_lines(name, m, free_names, train_free, sparsity_tol, scorer):
    # The detailed report section for one method
    lines = [f'COUNTERFACTUAL RESULTS: {name}']
    w = lines.append
    n = m['n_points']
    w(f'  validity (all {n} points, missing = invalid): {m["validity_all"]:.4f}')
    w(f'  validity (only the {m["n_found"]} points that got a counterfactual): {m["validity_found"]:.4f}')
    w(f'  coverage (>= 1 valid counterfactual): {m["coverage"]:.4f}')
    w(f'  search gave up (max_step reached): {m["gave_up"]} points')
    w(f'  average search steps per point: {m["steps"]:.1f}')
    w(f'  search time per point: mean {m["time_mean"]:.3f} s, median {m["time_median"]:.3f} s, '
      f'max {m["time_max"]:.3f} s')
    if m['n_approved']:
        w(f'  approved candidates kept after filtering: {m["n_kept"]} of {m["n_approved"]} '
          f'({m["n_kept"] / m["n_approved"]:.1%})')
    if not m['ok'].any():
        return lines
    w(f'  average L1 distance (raw units): {m["l1"].mean():.4f}   (median {np.median(m["l1"]):.4f})')
    w(f'  average L2 distance (raw units): {m["l2"].mean():.4f}   (median {np.median(m["l2"]):.4f})')
    w(f'  average L1 distance (standardized free features): {m["l1_std"].mean():.4f}')
    n_free = m['changed'].shape[1]
    w(f'  sparsity: average features changed {m["changed"].sum(1).mean():.2f} of {n_free} '
      f'(strict: {m["changed_exact"].sum(1).mean():.2f}; tolerance {sparsity_tol} x training std)')
    w('  share of counterfactuals changing each feature:')
    for fname, rate in zip(free_names, m['changed'].mean(0)):
        w(f'    {fname:40s} {rate * 100:5.1f}%')
    w(f'  plausibility (all features inside training range): {m["plaus"].all(1).mean():.4f}')
    for fname, bad, lo, hi in zip(free_names, (~m['plaus']).sum(0), train_free.min(0), train_free.max(0)):
        if bad:
            w(f'    {fname:40s} {bad} implausible values (training range {lo:g} .. {hi:g})')
    if scorer is not None:
        w(f'  dependency score (the chosen dependency model, lower = fits better): mean {m["dep_score"].mean():.3f}, '
          f'median {np.median(m["dep_score"]):.3f}')
        w(f'  share passing the pass line {scorer.threshold:.3f}: {m["dep_pass"].mean():.4f}')
    if 'true_score' in m:
        w(f'  TRUE dependency score (real equations): mean {m["true_score"].mean():.3f}, '
          f'median {np.median(m["true_score"]):.3f}; share respecting the true rules: {m["true_pass"].mean():.4f}')
    return lines


def main():
    args = get_args()
    np.random.seed(args.seed)
    tf.random.set_seed(args.seed)
    d = args.data_dir

    # ---------- 1. Load the data ----------
    judge, judge_line = None, None
    if args.data == 'heloc':
        data, types_dict, _ = Helpers.read_data(d + 'heloc_x.csv', d + 'heloc_types.csv')
        data_c, types_dict_c, _ = Helpers.read_data(d + 'heloc_x_c.csv', d + 'heloc_types_c.csv')
        y = np.loadtxt(d + 'heloc_y.csv', delimiter=',').reshape(-1, 1)
    elif args.data == 'gmsc':
        data, types_dict, _ = Helpers.read_data(d + 'give_me_x.csv', d + 'give_me_types.csv')
        data_c, types_dict_c, _ = Helpers.read_data(d + 'give_me_x_c.csv', d + 'give_me_types_c.csv')
        y = np.loadtxt(d + 'give_me_y.csv', delimiter=',').reshape(-1, 1)
    else:
        data, types_dict, data_c, types_dict_c, y = load_synthetic(args.syn_csv)
        judge = true_judge(args.syn_csv)
    n_input = data.shape[1] + data_c.shape[1]
    print(f'[*] data: {data.shape[0]} rows, {data.shape[1]} free + {data_c.shape[1]} conditioning features')

    # ---------- 2. Split and train the logistic regression ----------
    t0 = time.time()
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')   # lbfgs convergence warnings on the raw features
        ncf, clf, out, _, grid = Helpers.Read_Split_Data(args.test_size, 'RLinearR', data, data_c, y,
                                                         types_dict, types_dict_c,
                                                         normalization=bool(args.normalization))
    time_clf = time.time() - t0
    test_x, test_y = out['test']
    clf_acc = float(np.mean(clf.predict(test_x) == test_y.ravel()))
    print(f'[*] classifier: C={grid.best_params_["C"]:.4g}, test accuracy {clf_acc:.4f}, '
          f'{ncf} test points need a counterfactual')

    # ---------- 3. Train the C-CHVAE ----------
    model = CCHVAE(types_dict, types_dict_c, z_dim=args.z_dim, y_dim=args.y_dim, s_dim=args.s_dim,
                   learning_rate=args.learning_rate, degree_active=args.degree_active)
    t0 = time.time()
    history = Sampling.train_cchvae(model, out, types_dict, types_dict_c, args.batch_size, args.epochs)
    time_train = time.time() - t0

    # ---------- 4. Dependency graph (only if a dependency-aware method is requested) ----------
    methods = [s.strip() for s in args.methods.split(',') if s.strip()]
    for name in methods:
        if name not in DEP_MODES:
            raise ValueError(f'unknown method {name}; choose from {list(DEP_MODES)}')
    n_c = data_c.shape[1]
    n_free = data.shape[1]
    if args.data == 'synthetic':
        free_names, all_names = SYN_FREE, SYN_COND + SYN_FREE
    elif args.data == 'heloc':
        free_names = [f'x{i}' for i in range(n_free)]          # generic names (the types files carry no names)
        all_names = [f'c{i}' for i in range(n_c)] + free_names
    else:
        free_names = FREE_NAMES if len(FREE_NAMES) == n_free else [f'x{i}' for i in range(n_free)]
        all_names = (['age', 'NumberOfDependents'] if n_c == 2 else [f'c{i}' for i in range(n_c)]) + free_names
    train_free, train_cond = out['training'][1], out['training'][2]

    scorer, time_graph, n_val, dep_lines = None, 0.0, 0, []
    if any(DEP_MODES[m] != 'none' for m in methods):
        # Hold out val_share of the training rows: graph/GAT learned on the rest, pass line set on these
        perm = np.random.RandomState(args.seed).permutation(train_free.shape[0])
        n_val = int(args.val_share * len(perm))
        val_idx, fit_idx = perm[:n_val], perm[n_val:]
        t0 = time.time()
        scorer, dep_lines = build_scorer(args, train_cond[fit_idx], train_free[fit_idx],
                                         train_cond[val_idx], train_free[val_idx], all_names)
        time_graph = time.time() - t0
        print(f'[*] dependency model {args.dep_model} built in {time_graph:.1f} s, pass line {scorer.threshold:.3f}')

    if judge is not None:
        # Pass line of the TRUE score: 99% of real training people respect the true rules by this line
        judge_line = float(np.quantile(judge(train_cond, train_free), 0.99))
        print(f'[*] true-equation judge: pass line {judge_line:.3f} (99% of real training rows pass)')

    # ---------- 5. Counterfactual search + metrics, once per method ----------
    results, cf_files = {}, []
    os.makedirs(args.out_dir, exist_ok=True)
    # File-name tag: empty for the Milestone 1 setting (GMSC + linear_lingam), otherwise e.g. "synthetic_gat_full_"
    tag = '' if (args.data == 'gmsc' and args.dep_model == 'linear_lingam') else f'{args.data}_{args.dep_model}_'
    names = [f'c{i}' for i in range(n_c)] + [f'x{i}' for i in range(n_free)]
    header = ['point', 'cf_number', 'valid'] + ['orig_' + n for n in names] + ['cf_' + n for n in names]
    originals = out['test_counter'][0]
    for name in methods:
        print(f'[*] counterfactual search: {name}')
        np.random.seed(args.seed)            # same random darts for every method -> fair comparison
        t0 = time.time()
        cf, info = Sampling.counterfactual_search(model, out, types_dict, types_dict_c, clf, args.k, n_input,
                                                  args.degree_active, search_samples=args.search_samples,
                                                  step_size=args.step_size, max_step=args.max_step,
                                                  dependency=scorer, dep_mode=DEP_MODES[name],
                                                  dep_weight=args.dep_weight)
        m = evaluate(cf, info, clf, out, types_dict, n_c, args.k, args.sparsity_tol, scorer, judge, judge_line)
        m['time_search'] = time.time() - t0
        results[name] = m

        # Save this method's counterfactuals (Milestone 1 settings keep their old file names)
        rows = [[i, j, int(m['valid'][i, j])] + list(originals[i]) + list(cf[i, j])
                for i in range(m['n_points']) for j in range(args.k)]
        cf_file = os.path.join(args.out_dir, f'counterfactuals_{tag}{name}.csv')
        np.savetxt(cf_file, np.array(rows, dtype=float).reshape(-1, len(header)), delimiter=',',
                   header=','.join(header), comments='', fmt='%.6g')
        cf_files.append(cf_file)
    n_points = originals.shape[0]

    # ---------- 6. Report ----------
    here = os.path.dirname(os.path.abspath(__file__))
    py_tf2 = sorted(os.path.basename(f) for f in glob.glob(os.path.join(here, '*.py')))
    py_tests = [f for f in py_tf2 if f.startswith('test_')]
    py_all = glob.glob(os.path.join(here, '..', '**', '*.py'), recursive=True)
    py_all = [f for f in py_all if '.venv' not in f]

    dense = [m for m in model.submodules if isinstance(m, tf.keras.layers.Dense)]
    enc_dense = [m for m in model.encoder.submodules if isinstance(m, tf.keras.layers.Dense)]
    dec_dense = [m for m in model.decoder.submodules if isinstance(m, tf.keras.layers.Dense)]

    lines = []
    w = lines.append
    data_name = {'gmsc': 'Give Me Some Credit', 'heloc': 'HELOC'}.get(args.data, 'synthetic data (known true equations)')
    w(f'C-CHVAE (TF2 port) on {data_name}: ' + ', '.join(methods))
    w('=' * 60)
    w(f'command options: {vars(args)}')
    w('')
    w('DATA AND CLASSIFIER')
    w(f'  train rows {out["training"][1].shape[0]}, test rows {test_x.shape[0]} (test_size {args.test_size})')
    w(f'  logistic regression: C = {grid.best_params_["C"]:.4g}, test accuracy {clf_acc:.4f}')
    w(f'  test points predicted 1 (need a counterfactual): {n_points}')
    w('')

    if scorer is not None:
        lines.extend(dep_lines)
        w(f'  learned on {train_free.shape[0] - n_val} training rows; pass line set on {n_val} held-out '
          f'training rows ({args.dep_quantile:.0%} of them pass): {scorer.threshold:.3f}')
        w(f'  time to build the dependency model and pass line: {time_graph:.2f} s')
        orig_score = scorer.score(originals[:, :n_c], originals[:, n_c:])
        w(f'  for reference, the ORIGINAL rejected people: mean dependency score {orig_score.mean():.3f}, '
          f'{(orig_score <= scorer.threshold).mean():.1%} pass the line')
        w('  NOTE: the dependency score uses the same model that filter/rank use, so it favours them '
          'by construction')
        w('')
    if judge is not None:
        orig_true = judge(originals[:, :n_c], originals[:, n_c:])
        w('TRUE-EQUATION JUDGE (synthetic only; uses the real equations, independent of every method)')
        w(f'  pass line {judge_line:.3f} = 99th percentile of real training rows')
        w(f'  ORIGINAL rejected people: mean true score {orig_true.mean():.3f}, '
          f'{(orig_true <= judge_line).mean():.1%} respect the true rules')
        w('')

    if len(methods) > 1:
        w('COMPARISON (valid first counterfactuals)')
        w('  ' + 'metric'.ljust(44) + ''.join(c.rjust(12) for c in methods))

        def row(label, fn, fmt='{:.4f}'):
            vals = []
            for c in methods:
                try:
                    vals.append(fmt.format(fn(results[c])))
                except (KeyError, ValueError, ZeroDivisionError):
                    vals.append('-')
            w('  ' + label.ljust(44) + ''.join(v.rjust(12) for v in vals))

        row('validity (all points)', lambda r: r['validity_all'])
        row('coverage', lambda r: r['coverage'])
        row('search gave up (points)', lambda r: r['gave_up'], '{:d}')
        row('L1 distance, standardized (lower better)', lambda r: r['l1_std'].mean())
        row('L1 distance, raw units', lambda r: r['l1'].mean(), '{:.1f}')
        row('L2 distance, raw units', lambda r: r['l2'].mean(), '{:.1f}')
        row(f'features changed of {n_free} (lower = sparser)', lambda r: r['changed'].sum(1).mean(), '{:.2f}')
        row('plausibility (all in training range)', lambda r: r['plaus'].all(1).mean())
        row('dependency score (lower better)', lambda r: r['dep_score'].mean(), '{:.3f}')
        row('share passing dependency line', lambda r: r['dep_pass'].mean())
        if judge is not None:
            row('TRUE score, real equations (lower better)', lambda r: r['true_score'].mean(), '{:.3f}')
            row('share respecting the TRUE rules', lambda r: r['true_pass'].mean())
        row('search steps per point', lambda r: r['steps'], '{:.1f}')
        row('search time per point (s)', lambda r: r['time_mean'], '{:.3f}')
        row('approved candidates kept', lambda r: r['n_kept'] / r['n_approved'], '{:.1%}')
        w('')

    for name in methods:
        lines.extend(method_lines(name, results[name], free_names, train_free, args.sparsity_tol, scorer))
        w('')

    w('TRAINING LOSS PER EPOCH (loss = -ELBO with reconstruction weight '
      f'{Evaluation.RECONSTRUCTION_WEIGHT})')
    for h in history:
        w(f'  epoch {h["epoch"]:3d}  tau {h["tau"]:.3f}  loss {h["loss"]:.4f}  '
          f'loglik {h["loglik"]:.4f}  KL_z {h["KL_z"]:.4f}  KL_s {h["KL_s"]:.4f}')
    w(f'  loss went down: {history[-1]["loss"] < history[0]["loss"]}')
    w('')
    w('TIME')
    w(f'  classifier (split + 2 grid searches): {time_clf:.1f} s')
    w(f'  C-CHVAE training: {time_train:.1f} s')
    if scorer is not None:
        w(f'  dependency model ({args.dep_model}) + pass line: {time_graph:.1f} s')
    for name in methods:
        r = results[name]
        w(f'  counterfactual search, {name}: {r["time_search"]:.1f} s '
          f'(per point: mean {r["time_mean"]:.3f} s, median {r["time_median"]:.3f} s, max {r["time_max"]:.3f} s)')
    w('')
    w('MODEL AND TRAINING SETTINGS')
    w(f'  z_dim {args.z_dim}, s_dim {args.s_dim}, y_dim {args.y_dim} per feature '
      f'(y total {model.y_dim_output})')
    w(f'  batch size {args.batch_size}, epochs {args.epochs}, Adam learning rate {args.learning_rate}')
    w('  Gumbel-softmax temperature: tau = max(1 - 0.001 * epoch, 0.001); test time uses argmax')
    w(f'  number of dense (linear) layers: {len(dense)} '
      f'(encoder {len(enc_dense)}, decoder {len(dec_dense)}); all linear, no activation')
    w('  each layer: name, input size -> units, parameters')
    for m in dense:
        n_in = int(m.kernel.shape[0])
        w(f'    {m.name:22s} {n_in:3d} -> {m.units:3d}   {m.count_params():4d}')
    w(f'  total trainable parameters: {model.n_trainable_params()}')
    w('')
    w('PROJECT SIZE')
    w(f'  .py files in code_tf2: {len(py_tf2)} ({len(py_tf2) - len(py_tests)} code + {len(py_tests)} tests)')
    w(f'    code : {", ".join(f for f in py_tf2 if f not in py_tests)}')
    w(f'    tests: {", ".join(py_tests)}')
    w(f'  .py files in the whole project (code + code_tf2, no .venv): {len(py_all)}')
    w('  limit to compare with: 20')
    w('')
    w('counterfactuals saved to: ' + ', '.join(cf_files))

    # Baseline alone keeps its old file name; a comparison run gets its own file
    report = '\n'.join(lines)
    print('\n' + report)
    out_name = 'results_baseline.txt' if methods == ['baseline'] else 'results_dependency.txt'
    out_name = tag + out_name               # e.g. synthetic_gat_full_results_dependency.txt
    with open(os.path.join(args.out_dir, out_name), 'w') as f:
        f.write(report + '\n')


if __name__ == '__main__':
    main()