import numpy as np
from sklearn.linear_model import LinearRegression, LassoLarsIC
from sklearn.preprocessing import StandardScaler


def slog(x):
    # log(1 + |x|) keeping the sign: tames skewed features (income, counts) and works for negatives
    return np.sign(x) * np.log1p(np.abs(x))


# -----------------------------------------------------------------------------------#
# DirectLiNGAM (Shimizu et al., 2011) with the pairwise measure of Hyvarinen & Smith (2013)
# -----------------------------------------------------------------------------------#

def _log_cosh(u):
    # log(cosh(u)) written so it never overflows for large |u|
    a = np.abs(u)
    return a + np.log1p(np.exp(-2.0 * a)) - np.log(2.0)


def _entropy(u):
    # Approximate entropy of a standardized variable (maximum-entropy approximation).
    # A bell curve has the highest entropy; non-Gaussian variables have lower entropy.
    k1, k2, gamma = 79.047, 7.4129, 0.37457
    return ((1 + np.log(2 * np.pi)) / 2
            - k1 * (np.mean(_log_cosh(u)) - gamma) ** 2
            - k2 * (np.mean(u * np.exp(-u ** 2 / 2))) ** 2)


def _residual(xi, xj):
    # What is left of xi after removing the part a linear regression on xj explains
    return xi - (np.cov(xi, xj)[0, 1] / np.var(xj)) * xj


def _diff_mutual_info(xi, xj, ri_j, rj_i):
    # Positive if "xi -> xj" fits the data better than "xj -> xi"
    return (_entropy(xj) + _entropy(ri_j / np.std(ri_j))) - (_entropy(xi) + _entropy(rj_i / np.std(rj_i)))


class DirectLiNGAM:
    # Learns a causal order and a weighted graph B where B[j, k] != 0 means "feature k -> feature j".

    def __init__(self, first=()):
        # first: features that must come first in the order (they cannot have later features as causes)
        self.first = list(first)

    def _most_exogenous(self, X, U):
        # Among the remaining features U, find the one that looks most like a cause of all others
        forced = [i for i in self.first if i in U]
        candidates = forced if forced else list(U)
        if len(candidates) == 1:
            return candidates[0]
        std = {i: (X[:, i] - X[:, i].mean()) / X[:, i].std() for i in U}
        scores = []
        for i in candidates:
            m = 0.0
            for j in U:
                if i == j:
                    continue
                ri_j = _residual(std[i], std[j])
                rj_i = _residual(std[j], std[i])
                # penalize every pair where "i is a cause of j" fits worse than the reverse
                m += min(0.0, _diff_mutual_info(std[i], std[j], ri_j, rj_i)) ** 2
            scores.append(-m)
        return candidates[int(np.argmax(scores))]

    def fit(self, X):
        X = np.asarray(X, dtype=float)
        n_features = X.shape[1]
        Xr = X.copy()
        U = list(range(n_features))
        order = []

        # Steps 1-2: pick the most upstream feature, remove its influence from the rest, repeat
        for _ in range(n_features):
            m = self._most_exogenous(Xr, U)
            for i in U:
                if i != m:
                    Xr[:, i] = _residual(Xr[:, i], Xr[:, m])
            order.append(m)
            U.remove(m)
        self.causal_order_ = order

        # Step 3: arrows = adaptive-lasso regression of each feature on the ones before it
        B = np.zeros((n_features, n_features))
        X_std = StandardScaler().fit_transform(X)
        for pos in range(1, n_features):
            target, preds = order[pos], np.array(order[:pos])
            ols = LinearRegression().fit(X_std[:, preds], X_std[:, target])
            weight = np.abs(ols.coef_)                       # adaptive weights (gamma = 1)
            lasso = LassoLarsIC(criterion='bic').fit(X_std[:, preds] * weight, X_std[:, target])
            keep = np.abs(lasso.coef_ * weight) > 0.0
            if keep.any():
                # refit the surviving arrows on the original scale to get their real weights
                B[target, preds[keep]] = LinearRegression().fit(X[:, preds[keep]], X[:, target]).coef_
        self.adjacency_matrix_ = B
        return self


# -----------------------------------------------------------------------------------#
# Dependency score of a (counterfactual) person, using the learned graph
# -----------------------------------------------------------------------------------#

class DependencyScorer:
    # Learns the graph on training rows, sets the pass line on validation rows,
    # and scores how much a person breaks the learned "child = parents" relationships.

    def __init__(self, train_cond, train_free, val_cond, val_free, quantile=0.95):
        self.n_c = train_cond.shape[1]
        X = slog(np.c_[train_cond, train_free])

        # Graph over ALL features; age/dependents (conditioning) are forced to come first
        self.lingam = DirectLiNGAM(first=range(self.n_c)).fit(X)
        self.B = self.lingam.adjacency_matrix_

        # Typical prediction error of every feature on the training data
        resid = X - X @ self.B.T
        self.mean, self.std = resid.mean(0), resid.std(0) + 1e-12

        # Only changeable features that have at least one parent are checked
        self.targets = [j for j in range(self.n_c, X.shape[1]) if np.any(self.B[j] != 0)]

        # Pass line: `quantile` of real validation people pass
        self.threshold = float(np.quantile(self.score(val_cond, val_free), quantile))

    def feature_z(self, cond, free):
        # |surprise| per checked feature: (actual - expected from parents), in training-spread units
        X = slog(np.c_[cond, free])
        resid = X - X @ self.B.T
        return np.abs(resid[:, self.targets] - self.mean[self.targets]) / self.std[self.targets]

    def score(self, cond, free):
        # One number per person: root-mean-square surprise over the checked features (0 = perfect fit)
        z = self.feature_z(cond, free)
        return np.sqrt(np.mean(z ** 2, axis=1)) if z.shape[1] else np.zeros(len(free))

    def passes(self, cond, free):
        return self.score(cond, free) <= self.threshold

    def edges(self, names):
        # Readable list of the learned arrows "parent -> child (weight)"
        out = []
        for j in range(self.B.shape[0]):
            for k in np.nonzero(self.B[j])[0]:
                out.append(f'{names[k]} -> {names[j]}  (weight {self.B[j, k]:+.3f})')
        return out


# ===================================================================================#
# DEEP LEARNING VERSION: a Graph Attention Network (GAT) that predicts each feature
# from its parents, and a dependency score built from its prediction errors.
# ===================================================================================#

import tensorflow as tf


class GatPredictor(tf.keras.Model):
    # One model for all features. Every feature is a node. For a target feature i it looks only at
    # the nodes that are i's parents (parent_mask[i, j] = 1 if j is a parent of i), decides how much
    # attention each parent deserves, mixes their information, and outputs a guess for x_i.

    def __init__(self, parent_mask, dim=16, heads=2, hidden=32, targets=None):
        super().__init__()
        M = np.asarray(parent_mask, dtype=np.float32)
        d = M.shape[0]
        assert np.all(np.diag(M) == 0), 'a feature cannot be its own parent'
        self.d, self.dim, self.heads = d, dim, heads
        self.M = tf.constant(M)
        self.log_M = tf.constant(np.where(M > 0, np.log(np.maximum(M, 1e-12)), -1e9).astype(np.float32))
        # Which features are predicted and scored: must have at least one parent (and be in `targets`)
        ok = M.sum(1) > 0
        if targets is not None:
            ok = ok & np.asarray(targets, dtype=bool)
        self.targets = tf.constant(ok.astype(np.float32))
        self.n_targets = int(ok.sum())

        init = tf.keras.initializers.RandomNormal(stddev=0.1)
        # Node embedding of feature j = value_j * w_val[j] + id_emb[j]   (id_emb = "which feature am I")
        # w_val has one row PER feature, so every feature's value points in its own direction. With one shared
        # w_val, the attention mix of the parents became a single weighted average of their values, and the GAT
        # could not tell which parent a value came from (it lost to linear regression on HELOC's 19 parents).
        self.w_val = self.add_weight(name='w_val', shape=(d, dim), initializer=init)
        self.id_emb = self.add_weight(name='id_emb', shape=(d, dim), initializer=init)
        # Query (from the target's ID only), key and value (from the parent's embedding)
        self.Wq = tf.keras.layers.Dense(heads * dim, use_bias=False)
        self.Wk = tf.keras.layers.Dense(heads * dim, use_bias=False)
        self.Wv = tf.keras.layers.Dense(heads * dim, use_bias=False)
        # Attention score = LeakyReLU(a_q . q_i + a_k . k_j)  (= a^T [q_i || k_j], split in two parts)
        self.a_q = self.add_weight(name='a_q', shape=(heads, dim), initializer=init)
        self.a_k = self.add_weight(name='a_k', shape=(heads, dim), initializer=init)
        # Output head: mixed parent information + the target's ID -> one number
        self.out1 = tf.keras.layers.Dense(hidden, activation='relu')
        self.out2 = tf.keras.layers.Dense(1)

    def call(self, x):
        # x: (rows, d) in the scoring space. Returns x_hat (rows, d) and the attention (rows, d, d, heads)
        b = tf.shape(x)[0]
        e = x[..., None] * self.w_val + self.id_emb                       # (b, d, dim): node embeddings
        q = tf.reshape(self.Wq(self.id_emb), (self.d, self.heads, self.dim))   # target i: ID only, never its value
        k = tf.reshape(self.Wk(e), (b, self.d, self.heads, self.dim))
        v = tf.reshape(self.Wv(e), (b, self.d, self.heads, self.dim))

        s_q = tf.einsum('ihe,he->ih', q, self.a_q)                        # (d, heads)
        s_k = tf.einsum('bjhe,he->bjh', k, self.a_k)                      # (b, d, heads)
        scores = tf.nn.leaky_relu(s_q[None, :, None, :] + s_k[:, None, :, :], 0.2)   # (b, i, j, heads)
        # Non-parents get a huge negative score. If the mask holds weights in (0, 1] (how often an arrow appeared
        # over several bootstrap graphs), log(weight) is added: an unstable parent gets less attention.
        # With a 0/1 mask this is exactly the old rule (log 1 = 0 for parents).
        scores += self.log_M[None, :, :, None]
        attn = tf.nn.softmax(scores, axis=2)                              # attention over parents j
        agg = tf.einsum('bijh,bjhe->bihe', attn, v)                       # weighted mix of the parents' values
        agg = tf.reshape(agg, (b, self.d, self.heads * self.dim))
        h = tf.concat([agg, tf.tile(self.id_emb[None], [b, 1, 1])], -1)
        x_hat = self.out2(self.out1(h))[..., 0]                           # (b, d)
        return x_hat, attn


def gat_loss(model, xb):
    # Mean squared error over the target features only (features without parents are ignored)
    x_hat, _ = model(xb)
    se = tf.square(xb - x_hat) * model.targets
    return tf.reduce_sum(se) / (tf.cast(tf.shape(xb)[0], tf.float32) * float(model.n_targets))


def fit_gat(X_fit, X_val, parent_mask, targets=None, dim=16, heads=2, hidden=32, epochs=60, batch=128,
            lr=3e-3, patience=6, seed=0, log=print):
    # Trains on X_fit, stops when the error on X_val has not improved for `patience` epochs,
    # and returns the model with its best weights.
    np.random.seed(seed)
    tf.random.set_seed(seed)
    model = GatPredictor(parent_mask, dim, heads, hidden, targets)
    opt = tf.keras.optimizers.Adam(lr)

    @tf.function
    def step(xb):
        with tf.GradientTape() as tape:
            loss = gat_loss(model, xb)
        opt.apply_gradients(zip(tape.gradient(loss, model.trainable_variables), model.trainable_variables))
        return loss

    X_val_t = tf.constant(X_val, tf.float32)
    best, best_w, bad = np.inf, None, 0
    n = X_fit.shape[0]
    for epoch in range(epochs):
        perm = np.random.permutation(n)
        for i in range(n // batch):
            step(tf.constant(X_fit[perm[i * batch:(i + 1) * batch]], tf.float32))
        val = float(gat_loss(model, X_val_t))
        log(f'  epoch {epoch + 1:2d}: validation error {val:.4f}')
        if val < best - 1e-5:
            best, best_w, bad = val, model.get_weights(), 0
        else:
            bad += 1
            if bad >= patience:
                break
    model.set_weights(best_w)
    return model


class GatScorer:
    # Same interface as DependencyScorer: .score(cond, free) and .threshold, with raw-unit inputs.
    # Score of a person = how far the GAT's guess is from the real value, in units of the typical error.

    def __init__(self, model, mean, std, mode='max'):
        # mean, std: the training mean/std used to build the scoring space (from DagGnn.prepare)
        self.model, self.mode = model, mode
        self.mean = tf.constant(mean, tf.float32)
        self.std = tf.constant(std, tf.float32)
        self.sigma, self.threshold = None, None

    def to_scoring_space(self, cond, free):
        # raw units -> slog -> standardize, all in TensorFlow so gradients can flow back to `free`
        x = tf.concat([tf.cast(cond, tf.float32), tf.cast(free, tf.float32)], 1)
        x = tf.sign(x) * tf.math.log1p(tf.abs(x))
        return (x - self.mean) / self.std

    def score_scaled(self, Xs):
        # Xs already in the scoring space. s_i = |x_i - x_hat_i| / sigma_i; total = max (or sum) over features
        x_hat, _ = self.model(Xs)
        z = tf.abs(Xs - x_hat) / self.sigma * self.model.targets
        return tf.reduce_max(z, 1) if self.mode == 'max' else tf.reduce_sum(z, 1)

    def score_tf(self, cond, free):
        return self.score_scaled(self.to_scoring_space(cond, free))

    def score(self, cond, free):
        return self.score_tf(tf.constant(cond, tf.float32), tf.constant(free, tf.float32)).numpy()

    def calibrate(self, X_val, quantile=0.99, threshold=None):
        # sigma_i = std of the validation residuals; pass line = `quantile` of real validation rows' scores
        Xv = tf.constant(X_val, tf.float32)
        x_hat, _ = self.model(Xv)
        self.sigma = tf.constant(np.std((Xv - x_hat).numpy(), axis=0) + 1e-6, tf.float32)
        scores = self.score_scaled(Xv).numpy()
        self.threshold = float(np.quantile(scores, quantile)) if threshold is None else float(threshold)
        return scores

    def passes(self, cond, free):
        return self.score(cond, free) <= self.threshold


def r2_per_feature(X_true, X_pred):
    # R^2 for every column: 1 = perfect, 0 = no better than always guessing the average
    sse = ((X_true - X_pred) ** 2).sum(0)
    sst = ((X_true - X_true.mean(0)) ** 2).sum(0)
    return 1.0 - sse / np.maximum(sst, 1e-12)


if __name__ == '__main__':
    # python Dependency.py --synthetic --syn_csv ... --syn_adj ...
    import argparse
    import os
    from sklearn.metrics import roc_auc_score
    from sklearn.linear_model import LinearRegression as LR
    import DagGnn

    p = argparse.ArgumentParser()
    p.add_argument('--syn_csv', default='', help='synthetic data (CSV with header)')
    p.add_argument('--syn_adj', default='', help='true graph of the synthetic data')
    p.add_argument('--gmsc', action='store_true', help='same as --dataset gmsc')
    p.add_argument('--dataset', default='', choices=['', 'gmsc', 'heloc'], help='use a real dataset instead')
    p.add_argument('--data_dir', default=None, help='folder of the real dataset (default: ../data/givme/ or ../data/heloc/)')
    p.add_argument('--graph', default='daggnn', choices=['daggnn', 'true', 'full'])
    p.add_argument('--threshold', type=float, default=0.2, help='DAG-GNN arrow threshold')
    p.add_argument('--A_file', default='', help='load a saved DAG-GNN weighted matrix instead of learning one')
    p.add_argument('--seed', type=int, default=619)
    p.add_argument('--out_dir', default='.')
    a = p.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)

    if a.gmsc:
        a.dataset = 'gmsc'
    if a.dataset:
        # ---- real data: the SAME split as run_baseline.py (test_size 0.1, random_state 619) ----
        # fit rows = 90% of the training rows (learn the graph and the GAT),
        # validation rows = the other 10% (early stopping, sigma, pass line; same rows run_baseline holds out),
        # test rows = the 10% test split (only used to measure R^2 and the corruption test).
        if a.graph == 'true':
            raise SystemExit(f'--graph true needs a known graph; {a.dataset} has none. Use daggnn or full.')
        free_tr, free_te, cond_tr, cond_te, names = DagGnn.load_real(a.dataset, a.data_dir)
        perm = np.random.RandomState(a.seed).permutation(free_tr.shape[0])
        n_val = int(0.1 * len(perm))
        val_idx, fit_idx = perm[:n_val], perm[n_val:]
        n_c = cond_tr.shape[1]                       # conditioning features: never changed, never predicted
        X_fit, mean, std = DagGnn.prepare(cond_tr[fit_idx], free_tr[fit_idx])          # mean/std from fit rows only
        X_val, _, _ = DagGnn.prepare(cond_tr[val_idx], free_tr[val_idx], mean, std)
        X_test, _, _ = DagGnn.prepare(cond_te, free_te, mean, std)
        d, B_true = X_fit.shape[1], None
    else:
        if not (a.syn_csv and a.syn_adj):
            raise SystemExit('give --syn_csv and --syn_adj, or use --gmsc')
        raw, names, B_true = DagGnn.load_synthetic(a.syn_csv, a.syn_adj)
        d, n_c = raw.shape[1], 1                     # `age` plays the role of the conditioning feature
        X_all, mean, std = DagGnn.prepare(raw[:, :n_c], raw[:, n_c:])
        perm = np.random.RandomState(a.seed).permutation(len(X_all))
        n_fit, n_val = int(0.7 * len(perm)), int(0.15 * len(perm))
        X_fit, X_val, X_test = X_all[perm[:n_fit]], X_all[perm[n_fit:n_fit + n_val]], X_all[perm[n_fit + n_val:]]
    print(f'rows: fit {len(X_fit)}, validation {len(X_val)}, test {len(X_test)}')

    # ---- the graph (B[i, j] = 1 means i -> j) ----
    allowed = np.ones((d, d)); allowed[:, :n_c] = 0  # nothing can cause the conditioning features
    A = None
    if a.graph == 'true':
        B = B_true
    elif a.graph == 'full':
        B = (np.ones((d, d)) - np.eye(d)).astype(int); B[:, :n_c] = 0
    else:
        if a.A_file:
            A = np.load(a.A_file)
        else:
            A = DagGnn.learn_dag_gnn(X_fit, allowed=allowed, seed=a.seed)
            np.save(os.path.join(a.out_dir, 'daggnn_A_weighted.npy'), A)
        B = DagGnn.binarize(A, a.threshold)
    vs_true = f';  vs true graph: {DagGnn.graph_scores(B_true, B)}' if B_true is not None else ''
    print(f'graph "{a.graph}": {int(B.sum())} arrows{vs_true}')
    if a.graph == 'daggnn':
        print('\n'.join('  ' + e for e in DagGnn.edge_list(B, names, A)))
        np.save(os.path.join(a.out_dir, f'daggnn_A_binary_{a.threshold}.npy'), B)
    M = DagGnn.parent_mask(B)                        # M[i, j] = 1 if j is a parent of i
    targets = np.arange(d) >= n_c                    # only the free features are predicted and scored

    # ---- (a) the old way: DirectLiNGAM's linear equations ----
    lin = DirectLiNGAM(first=range(n_c)).fit(X_fit)
    pred_a = X_test @ lin.adjacency_matrix_.T
    # ---- (b) DAG-GNN's own weights used as a linear equation: x_hat_j = sum_i A[i, j] * x_i ----
    pred_b = X_test @ A if A is not None else np.full_like(X_test, np.nan)
    # ---- (c) ordinary linear regression refit on the parents of the chosen graph ----
    pred_c = np.zeros_like(X_test)
    for i in range(d):
        par = np.nonzero(M[i])[0]
        if len(par):
            pred_c[:, i] = LR().fit(X_fit[:, par], X_fit[:, i]).predict(X_test[:, par])
    # ---- (d) the GAT ----
    print('training the GAT:')
    gat = fit_gat(X_fit, X_val, M, targets, seed=a.seed)
    pred_d = gat(tf.constant(X_test))[0].numpy()

    cols = [i for i in range(d) if M[i].sum() > 0 and targets[i]]
    print('\nR^2 on test rows (1 = perfect, 0 = useless), per feature that has parents')
    w0 = max(28, max(len(names[i]) for i in cols) + 2)    # width of the feature-name column
    print(f'{"feature":{w0}s}{"(a) LiNGAM":>12s}{"(b) DAG-GNN":>13s}{"(c) linear":>12s}{"(d) GAT":>10s}')
    rows = {k: r2_per_feature(X_test, v) for k, v in {'a': pred_a, 'b': pred_b, 'c': pred_c, 'd': pred_d}.items()}
    for i in cols:
        print(f'{names[i]:{w0}s}{rows["a"][i]:12.3f}{rows["b"][i]:13.3f}{rows["c"][i]:12.3f}{rows["d"][i]:10.3f}')
    avg = {k: (np.nan if np.all(np.isnan(rows[k][cols])) else np.mean(rows[k][cols])) for k in 'abcd'}
    print(f'{"average":{w0}s}' + ''.join(f'{avg[k]:{w}.3f}' for k, w in zip('abcd', (12, 13, 12, 10))))

    # ---- the score, and a corruption test: swap one feature of a test row with another row's value ----
    scorer = GatScorer(gat, mean, std, mode='max')
    scorer.calibrate(X_val, quantile=0.99)
    rng = np.random.RandomState(a.seed)
    X_bad = X_test.copy()
    target_cols = np.array(cols)
    which = rng.choice(target_cols, len(X_test))
    donors = rng.randint(0, len(X_test), len(X_test))
    X_bad[np.arange(len(X_test)), which] = X_test[donors, which]
    labels = np.r_[np.zeros(len(X_test)), np.ones(len(X_test))]
    gat_clean, gat_bad = scorer.score_scaled(tf.constant(X_test)).numpy(), scorer.score_scaled(tf.constant(X_bad)).numpy()
    # the old linear score, built the same way (max over features of |residual| / residual std)
    res_val = X_val - X_val @ lin.adjacency_matrix_.T
    sig = res_val.std(0) + 1e-6
    has_par = (lin.adjacency_matrix_ != 0).any(1) & targets
    lin_score = lambda X: (np.abs(X - X @ lin.adjacency_matrix_.T) / sig * has_par).max(1)
    print('\nCorruption test: can the score tell a real row from a row with one feature swapped in from another person?')
    print(f'  AUC of the old linear (DirectLiNGAM) score: {roc_auc_score(labels, np.r_[lin_score(X_test), lin_score(X_bad)]):.3f}')
    print(f'  AUC of the GAT score:                      {roc_auc_score(labels, np.r_[gat_clean, gat_bad]):.3f}')
    print(f'  (0.5 = guessing, 1.0 = perfect).  GAT pass line (99% of real validation rows pass): {scorer.threshold:.2f}')
    print(f'  share of corrupted rows the GAT line rejects: {(gat_bad > scorer.threshold).mean():.1%}')