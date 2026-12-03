# =====================================================================================
# DagGnn.py: learns WHICH features depend on which (the graph), with a neural network
# -------------------------------------------------------------------------------------
# DAG-GNN (Yu, Chen, Gao, Yu, ICML 2019): a small VAE whose encoder and decoder multiply
# the data by the graph matrix A. A is a learned d x d matrix; A[i, j] != 0 means
# "feature i is a parent of feature j" (i -> j). A "no cycles" penalty forces A to be a DAG.
#
# Its role in the project:
#   Replaces DirectLiNGAM as the graph learner. It only gives the graph STRUCTURE
#   (which arrows exist). The GAT (next step, in Dependency.py) then learns the equations.
# =====================================================================================
import numpy as np
import tensorflow as tf
from Dependency import slog


# -----------------------------------------------------------------------------------#
# 1. Prepare the data: exactly the same transform DirectLiNGAM used (slog), then standardize
# -----------------------------------------------------------------------------------#

def prepare(X_cond, X_free, mean=None, std=None):
    # Joins [conditioning | free] columns (the order used everywhere in the project),
    # applies slog = sign(x) * log(1 + |x|), then standardizes each column.
    # Pass mean/std of the TRAINING rows to transform other rows the same way.
    X = slog(np.c_[X_cond, X_free])
    if mean is None:
        mean, std = X.mean(0), X.std(0) + 1e-12
    return ((X - mean) / std).astype(np.float32), mean, std


# -----------------------------------------------------------------------------------#
# 2. The DAG-GNN model
# -----------------------------------------------------------------------------------#

class DagGnnModel(tf.keras.Model):
    def __init__(self, d, hidden=64, allowed=None):
        super().__init__()
        self.d = d
        # allowed[i, j] = 1 if the arrow i -> j may exist. The diagonal (self-arrows) is always off.
        allowed = np.ones((d, d)) if allowed is None else np.asarray(allowed, dtype=float)
        self.allowed = tf.constant(allowed * (1.0 - np.eye(d)), tf.float32)
        # The graph matrix A, starting at tiny random numbers
        self.A_raw = self.add_weight(name='A', shape=(d, d), trainable=True,
                                     initializer=tf.keras.initializers.RandomNormal(stddev=0.01))
        # Encoder: f1 (per node) -> mix with the graph -> mean and log-variance of Z
        self.enc1 = tf.keras.layers.Dense(hidden, activation='relu')
        self.enc_mu = tf.keras.layers.Dense(1)
        self.enc_logvar = tf.keras.layers.Dense(1)
        # Decoder: f3 (per node) -> mix with the inverse graph -> f4
        self.dec1 = tf.keras.layers.Dense(hidden, activation='relu')
        self.dec2 = tf.keras.layers.Dense(1)

    def adjacency(self):
        # The A used everywhere: learned values, with forbidden arrows and the diagonal set to 0
        return self.A_raw * self.allowed

    def call(self, x):
        # x: (rows, d), one number per feature
        A = self.adjacency()
        eye = tf.eye(self.d)
        M = eye - tf.transpose(A)                 # (I - A^T): "each feature minus its parents"
        M_inv = tf.linalg.inv(M)                  # (I - A^T)^-1: "rebuild each feature from its parents"

        h = self.enc1(x[..., None])               # (rows, d, hidden): every feature is a node
        mixed = tf.einsum('ij,bjh->bih', M, h)    # row i of the result = h_i - sum of its parents' h_j
        mu, logvar = self.enc_mu(mixed), self.enc_logvar(mixed)       # (rows, d, 1)
        z = mu + tf.exp(0.5 * logvar) * tf.random.normal(tf.shape(mu))  # sample Z (reparameterization)

        h2 = self.dec1(z)
        mixed2 = tf.einsum('ij,bjh->bih', M_inv, h2)
        x_hat = self.dec2(mixed2)[..., 0]         # (rows, d)
        return x_hat, mu, logvar


def acyclicity(A, d):
    # h(A) = trace[(I + A*A/d)^d] - d.   It is 0 if the graph has no cycles, and > 0 otherwise
    # (A*A is the element-wise square: it keeps the weights positive).
    M = tf.eye(d) + A * A / d
    P = M
    for _ in range(d - 1):      # multiply M by itself d times in total (TensorFlow has no matrix_power)
        P = tf.matmul(P, M)
    return tf.linalg.trace(P) - d


def learn_dag_gnn(X, allowed=None, hidden=64, batch=256, lr=3e-3, steps_per_round=1000,
                  max_rounds=12, h_tol=1e-8, l1=0.0, seed=0, log=print):
    # X: standardized array (rows, d) from prepare(). Returns the weighted adjacency A (d x d).
    # Training = "augmented Lagrangian": minimize  loss + lam * h + (c/2) * h^2.
    # After every round: lam grows by c*h, and c is multiplied by 10 if h did not shrink enough.
    np.random.seed(seed)
    tf.random.set_seed(seed)
    rng = np.random.RandomState(seed)
    n, d = X.shape
    model = DagGnnModel(d, hidden, allowed)
    opt = tf.keras.optimizers.Adam(lr)

    @tf.function
    def train_step(xb, lam, c):
        with tf.GradientTape() as tape:
            x_hat, mu, logvar = model(xb)
            recon = 0.5 * tf.reduce_mean(tf.reduce_sum(tf.square(xb - x_hat), 1))
            kl = 0.5 * tf.reduce_mean(tf.reduce_sum(tf.exp(logvar) + tf.square(mu) - 1.0 - logvar, [1, 2]))
            A = model.adjacency()
            h = acyclicity(A, d)
            loss = recon + kl + lam * h + 0.5 * c * h * h + l1 * tf.reduce_sum(tf.abs(A))
        grads = tape.gradient(loss, model.trainable_variables)
        opt.apply_gradients(zip(grads, model.trainable_variables))
        return recon, kl, h

    lam, c, h_prev = 0.0, 1.0, np.inf
    for rnd in range(max_rounds):
        for _ in range(steps_per_round):
            xb = tf.constant(X[rng.randint(0, n, batch)])
            recon, kl, h = train_step(xb, tf.constant(lam, tf.float32), tf.constant(c, tf.float32))
        h = float(acyclicity(model.adjacency(), d))
        log(f'  round {rnd + 1:2d}: recon {float(recon):.3f}  kl {float(kl):.3f}  h(A) {h:.2e}  lam {lam:.2e}  c {c:.0e}')
        if h <= h_tol:
            break
        lam += c * h
        if h > 0.25 * h_prev:
            c = min(c * 10.0, 1e8)
        h_prev = h
    return model.adjacency().numpy()


# -----------------------------------------------------------------------------------#
# 3. From the weighted A to the final yes/no graph
# -----------------------------------------------------------------------------------#

def is_dag(B):
    # True if the 0/1 matrix B has no cycle: repeatedly remove features that have no incoming arrow
    B = (np.asarray(B) != 0).astype(int).copy()
    left = list(range(B.shape[0]))
    while left:
        roots = [j for j in left if B[:, j][left].sum() == 0]
        if not roots:
            return False
        left = [j for j in left if j not in roots]
    return True


def binarize(A, threshold=0.3):
    # Keep arrow i -> j if |A[i, j]| > threshold. If that leaves a cycle, drop the weakest
    # arrow of the cycle part until none is left. Returns the 0/1 matrix.
    B = (np.abs(A) > threshold).astype(int)
    np.fill_diagonal(B, 0)
    while not is_dag(B):
        weights = np.where(B == 1, np.abs(A), np.inf)
        i, j = np.unravel_index(np.argmin(weights), weights.shape)
        B[i, j] = 0
    assert is_dag(B)
    return B


def parent_mask(B):
    # B[i, j] = 1 means i -> j. The GAT needs M[i, j] = 1 if j is a PARENT OF i, so M = B transposed.
    M = np.asarray(B).T.copy()
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            assert M[i, j] == B[j, i]          # the easy bug to make: forgetting this transpose
    return M

def edge_stability(X, allowed=None, n_boot=5, threshold=0.2, seed=0, log=print, **kwargs):
    # Graph uncertainty (final delivery): learn the DAG-GNN graph n_boot times, each on a bootstrap resample of
    # the rows, and return F[i, j] = share of the graphs that contain the arrow i -> j (0 = never, 1 = always).
    # Used as soft parent weights for the GAT: parent_mask(F) instead of parent_mask(B).
    rng = np.random.RandomState(seed)
    F = np.zeros((X.shape[1], X.shape[1]))
    for b in range(n_boot):
        rows = rng.randint(0, X.shape[0], X.shape[0])           # bootstrap: draw rows with replacement
        log(f'  bootstrap graph {b + 1}/{n_boot}')
        A = learn_dag_gnn(X[rows], allowed=allowed, seed=seed + b, log=lambda *_: None, **kwargs)
        F += binarize(A, threshold)
    return F / n_boot

def edge_list(B, names, A=None):
    out = []
    for i, j in zip(*np.nonzero(B)):
        w = f'  (weight {A[i, j]:+.3f})' if A is not None else ''
        out.append(f'{names[i]} -> {names[j]}{w}')
    return out


def graph_scores(B_true, B_est):
    # Compare a learned graph with the true one: SHD, TPR, FDR (arrows must point the same way)
    B_true, B_est = (np.asarray(B_true) != 0), (np.asarray(B_est) != 0)
    tp = int((B_true & B_est).sum())
    fp = int((~B_true & B_est).sum())
    fn = int((B_true & ~B_est).sum())
    reversed_ = int((B_true.T & B_est & ~B_true).sum())   # right pair, wrong direction
    shd = fp + fn - reversed_                              # a reversed arrow counts once, not twice
    return {'shd': shd, 'tpr': tp / max(B_true.sum(), 1), 'fdr': fp / max(B_est.sum(), 1)}


# -----------------------------------------------------------------------------------#
# 4. Run it: `python DagGnn.py --synthetic` (the team's synthetic data, true graph known)
#            `python DagGnn.py --gmsc` (real data, compare with DirectLiNGAM)
# -----------------------------------------------------------------------------------#

def load_synthetic(csv_path, adjacency_path):
    # Reads the team's synthetic data (10 features + `default`) and its true graph.
    # Returns the 10 feature columns (the label is dropped), their names, and the true 0/1 graph
    # where B[i, j] = 1 means feature i -> feature j (rows = parents, columns = children).
    with open(csv_path) as f:
        header = f.readline().strip().split(',')
    data = np.loadtxt(csv_path, delimiter=',', skiprows=1)
    keep = [k for k, name in enumerate(header) if name != 'default']
    names = [header[k] for k in keep]
    B_true = np.loadtxt(adjacency_path, delimiter=',', skiprows=1, usecols=range(1, len(names) + 1)).astype(int)
    return data[:, keep], names, B_true


# Real datasets: file names and feature names (conditioning features first, then free features)
GMSC_NAMES = ['age', 'NumberOfDependents', 'RevolvingUtilizationOfUnsecuredLines',
              'NumberOfTime30-59DaysPastDueNotWorse', 'DebtRatio', 'MonthlyIncome',
              'NumberOfOpenCreditLinesAndLoans', 'NumberOfTimes90DaysLate', 'NumberRealEstateLoansOrLines',
              'NumberOfTime60-89DaysPastDueNotWorse']
HELOC_NAMES = ['ExternalRiskEstimate', 'MSinceOldestTradeOpen', 'AverageMInFile',          # conditioning (fixed)
               'MSinceMostRecentTradeOpen', 'NumSatisfactoryTrades', 'NumTrades60Ever2DerogPubRec',
               'NumTrades90Ever2DerogPubRec', 'PercentTradesNeverDelq', 'MaxDelq2PublicRecLast12M',
               'MaxDelqEver', 'NumTotalTrades', 'NumTradesOpeninLast12M', 'PercentInstallTrades',
               'NumInqLast6M', 'NumInqLast6Mexcl7days', 'NetFractionRevolvingBurden',
               'NumRevolvingTradesWBalance', 'NumInstallTradesWBalance',
               'NumBank2NatlTradesWHighUtilization', 'PercentTradesWBalance']
REAL_DATA = {'gmsc': ('../data/givme/', 'give_me', GMSC_NAMES),
             'heloc': ('../data/heloc/', 'heloc', HELOC_NAMES)}


def load_real(dataset, data_dir=None):
    # Loads a real dataset and makes the SAME train/test split as run_baseline.py (test 10%, random_state 619).
    # Returns free_train, free_test, cond_train, cond_test, names (conditioning names first).
    from sklearn.model_selection import train_test_split
    default_dir, prefix, names = REAL_DATA[dataset]
    d = data_dir or default_dir
    free = np.loadtxt(d + prefix + '_x.csv', delimiter=',', ndmin=2)
    cond = np.loadtxt(d + prefix + '_x_c.csv', delimiter=',', ndmin=2)
    assert free.shape[1] + cond.shape[1] == len(names), 'column count does not match the feature names'
    free_tr, free_te, cond_tr, cond_te = train_test_split(free, cond, random_state=619, test_size=0.1)
    return free_tr, free_te, cond_tr, cond_te, names


if __name__ == '__main__':
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument('--synthetic', action='store_true')
    p.add_argument('--syn_csv', default='synthetic_credit_clean.csv')
    p.add_argument('--syn_adj', default='true_adjacency.csv')
    p.add_argument('--no_slog', action='store_true', help='skip the log transform (synthetic only)')
    p.add_argument('--gmsc', action='store_true', help='same as --dataset gmsc')
    p.add_argument('--dataset', default='', choices=['', 'gmsc', 'heloc'], help='a real dataset')
    p.add_argument('--data_dir', default=None, help='folder of the real dataset (default: ../data/givme/ or ../data/heloc/)')
    p.add_argument('--seed', type=int, default=619)
    p.add_argument('--rounds', type=int, default=12)
    p.add_argument('--steps', type=int, default=1000)
    p.add_argument('--l1', type=float, default=0.0, help='penalty on the size of the arrows (0 = off)')
    p.add_argument('--out_dir', default='.')
    a = p.parse_args()

    if a.synthetic:
        from Dependency import DirectLiNGAM
        raw, names, B_true = load_synthetic(a.syn_csv, a.syn_adj)
        X = raw if a.no_slog else slog(raw)
        X = ((X - X.mean(0)) / (X.std(0) + 1e-12)).astype(np.float32)
        print(f'synthetic data: {X.shape[0]} rows, {X.shape[1]} features, {int(B_true.sum())} true arrows')
        print('true arrows:'); print('\n'.join('  ' + e for e in edge_list(B_true, names)))
        # Same rule as the real pipeline: age is a root (nothing can cause it)
        age = names.index('age')
        allowed = np.ones((X.shape[1], X.shape[1]))
        allowed[:, age] = 0
        lin = DirectLiNGAM(first=[age]).fit(X)
        B_lin = (lin.adjacency_matrix_.T != 0).astype(int)      # LiNGAM stores [child, parent]; we use [parent, child]
        print(f'\nDirectLiNGAM: {graph_scores(B_true, B_lin)}')
        print('\n'.join('  ' + e for e in edge_list(B_lin, names)))
        A = learn_dag_gnn(X, allowed=allowed, seed=a.seed, max_rounds=a.rounds, steps_per_round=a.steps, l1=a.l1)
        for thr in (0.1, 0.2, 0.3, 0.4):
            B = binarize(A, thr)
            print(f'\nDAG-GNN, threshold {thr}: {graph_scores(B_true, B)}')
            print('\n'.join('  ' + e for e in edge_list(B, names, A)))
    if a.gmsc:
        a.dataset = 'gmsc'
    if a.dataset:
        import os
        from Dependency import DirectLiNGAM
        # Same split and same held-out rows as run_baseline.py
        free_tr, _, cond_tr, _, names = load_real(a.dataset, a.data_dir)
        perm = np.random.RandomState(a.seed).permutation(free_tr.shape[0])
        fit_idx = perm[int(0.1 * len(perm)):]
        n_c = cond_tr.shape[1]
        print(f'{a.dataset}: {len(fit_idx)} fit rows, {n_c} conditioning + {free_tr.shape[1]} free features')
        X, mean, std = prepare(cond_tr[fit_idx], free_tr[fit_idx])
        # age and dependents cannot be children (same rule as DirectLiNGAM's "first")
        allowed = np.ones((X.shape[1], X.shape[1]))
        allowed[:, :n_c] = 0
        A = learn_dag_gnn(X, allowed=allowed, seed=a.seed, max_rounds=a.rounds, steps_per_round=a.steps, l1=a.l1)
        os.makedirs(a.out_dir, exist_ok=True)
        np.save(os.path.join(a.out_dir, 'daggnn_A_weighted.npy'), A)
        print('\nDirectLiNGAM edges (for comparison):')
        lin = DirectLiNGAM(first=range(n_c)).fit(slog(np.c_[cond_tr[fit_idx], free_tr[fit_idx]]))
        B_lin = (lin.adjacency_matrix_.T != 0).astype(int)      # LiNGAM stores B[child, parent]; we use [parent, child]
        print('\n'.join('  ' + e for e in edge_list(B_lin, names)))
        for thr in (0.1, 0.2, 0.3, 0.4):
            B = binarize(A, thr)
            np.save(os.path.join(a.out_dir, f'daggnn_A_binary_{thr}.npy'), B)
            print(f'\nDAG-GNN edges at threshold {thr} ({int(B.sum())} edges):')
            print('\n'.join('  ' + e for e in edge_list(B, names, A)))