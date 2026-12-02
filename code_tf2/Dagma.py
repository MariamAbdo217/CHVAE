# =====================================================================================
# Dagma.py: learns WHICH features depend on which (the graph), a second way
# -------------------------------------------------------------------------------------
# DAGMA (Bello, Aragam, Ravikumar, NeurIPS 2022), nonlinear version (DAGMA-MLP), in TF2.
#
# Idea, in plain words:
#   Every feature j gets its own small neural network that tries to predict feature j
#   from the other features. If the network for j ignores feature i, there is no arrow i -> j.
#   The size of the first-layer weights from i into network j is the "strength" of i -> j.
#   A "no cycles" penalty (log-determinant) keeps the arrows from forming loops.
#
# How it differs from DagGnn.py:
#   * DAG-GNN is a VAE (encoder, decoder, noise). DAGMA has no VAE: just "predict j from the rest".
#   * The no-cycles penalty is different. DAG-GNN uses tr[(I + A*A/d)^d] - d. DAGMA uses
#       h_s(A) = -log det(s*I - A*A) + d*log(s)
#     which is zero exactly when A has no cycles, and has better gradients than the trace version.
#   * The training schedule is different: "path following". We solve the problem several times
#     with the cycle penalty getting stronger and the fit term weaker (mu goes 1, 0.1, 0.01, ...).
#
# Same output as DagGnn.learn_dag_gnn: a weighted d x d matrix A, A[i, j] = strength of i -> j.
# Use DagGnn.binarize(A, threshold) to turn it into the yes/no graph.
# =====================================================================================
import numpy as np
import tensorflow as tf


class DagmaMLP(tf.keras.Model):
    # One small MLP per feature j:  x_j  ~  W2_j . sigmoid(sum_i x_i * W1[i, j, :] + b1_j) + b2_j
    # allowed[i, j] = 1 means "feature i may be a parent of feature j" (age / dependents get a zero column)
    def __init__(self, d, hidden=10, allowed=None, seed=0):
        super().__init__()
        self.d, self.hidden = d, hidden
        allowed = np.ones((d, d)) if allowed is None else np.array(allowed, dtype=float)
        np.fill_diagonal(allowed, 0.0)                    # a feature is never its own parent
        self.allowed = tf.constant(allowed[:, :, None], tf.float32)
        init = tf.keras.initializers.GlorotUniform(seed=seed)
        self.W1 = tf.Variable(init((d, d, hidden)) * 0.5, name='W1')
        self.b1 = tf.Variable(tf.zeros((d, hidden)), name='b1')
        self.W2 = tf.Variable(init((d, hidden)), name='W2')
        self.b2 = tf.Variable(tf.zeros((d,)), name='b2')
        self.params = [self.W1, self.b1, self.W2, self.b2]   # kept in a list so it works in every Keras version

    def masked_W1(self):
        return self.W1 * self.allowed

    def call(self, x):
        z = tf.einsum('ni,ijh->njh', x, self.masked_W1()) + self.b1
        return tf.einsum('njh,jh->nj', tf.sigmoid(z), self.W2) + self.b2

    def adjacency(self):
        # A[i, j] = size of all first-layer weights from feature i into the network of feature j
        return tf.sqrt(tf.reduce_sum(tf.square(self.masked_W1()), axis=2) + 1e-12) * (1.0 - tf.eye(self.d))


def acyclicity_logdet(A, s):
    # DAGMA's no-cycles measure. h = 0 means no cycles. Needs s*I - A*A to have a positive
    # determinant (A small enough); returns (h, ok) and ok = False when that fails.
    d = A.shape[0]
    sign, logdet = tf.linalg.slogdet(s * tf.eye(d) - A * A)
    ok = tf.logical_and(sign > 0, tf.math.is_finite(logdet))
    return -logdet + d * np.log(s), ok


def column_kinds(raw, tol=1e-9):
    # Picks the loss for each column from the RAW (untransformed) data:
    #   'binary'   : only the values 0 and 1                      -> cross-entropy
    #   'poisson'  : whole numbers, never negative, 3+ values      -> Poisson (count) loss
    #   'gaussian' : everything else (continuous)                  -> squared error
    # Multi-class categorical columns are NOT handled yet (they need one node for several one-hot columns).
    kinds = []
    for j in range(raw.shape[1]):
        v = np.asarray(raw[:, j], dtype=float)
        u = np.unique(v)
        whole = np.all(np.abs(v - np.round(v)) < tol) and v.min() >= 0
        if whole and len(u) == 2 and set(u.tolist()) <= {0.0, 1.0}:
            kinds.append('binary')
        elif whole and len(u) >= 3:
            kinds.append('poisson')
        else:
            kinds.append('gaussian')
    return kinds


def learn_dagma(X, allowed=None, hidden=10, mu_init=1.0, mu_factor=0.1, s_values=(1.0, 0.9, 0.8, 0.7),
                steps=(3000, 3000, 3000, 6000), lr=1e-3, l1=0.02, l2=0.005, seed=0, log=print,
                kinds=None, raw=None):
    # X: standardized array (rows, d) from DagGnn.prepare(). Returns the weighted adjacency A (d x d).
    # Path following: for each (mu, s) stage minimize   mu * (fit + l1*|W1| + l2*|W2|^2) + h_s(A).
    # Early stages (big mu): the fit dominates. Late stages (small mu): the no-cycles term dominates.
    # kinds / raw (optional): one loss per column. kinds[j] is 'gaussian', 'poisson' or 'binary' (see column_kinds),
    #   raw is the untransformed data (rows, d). X is still what the networks SEE (standardized);
    #   raw is what a Poisson / binary column is scored AGAINST. With kinds=None every column is Gaussian
    #   (squared error on X), which is the original behaviour.
    np.random.seed(seed)
    tf.random.set_seed(seed)
    n, d = X.shape
    kinds = ['gaussian'] * d if kinds is None else list(kinds)
    Yraw = tf.constant(np.asarray(raw if raw is not None else X, dtype=np.float32))
    X = tf.constant(X, tf.float32)
    g_mask = tf.constant([[1.0 if k == 'gaussian' else 0.0 for k in kinds]], tf.float32)
    p_mask = tf.constant([[1.0 if k == 'poisson' else 0.0 for k in kinds]], tf.float32)
    b_mask = tf.constant([[1.0 if k == 'binary' else 0.0 for k in kinds]], tf.float32)
    log('  losses: ' + ', '.join(f'{j}:{k}' for j, k in enumerate(kinds)))
    model = DagmaMLP(d, hidden, allowed, seed)
    mu = mu_init

    for stage, (s, n_steps) in enumerate(zip(s_values, steps)):
        opt = tf.keras.optimizers.Adam(lr, beta_1=0.99, beta_2=0.999)
        good = [v.numpy().copy() for v in model.params]
        cur_lr, mu_t = lr, tf.constant(mu, tf.float32)

        @tf.function
        def step(mu_t):
            with tf.GradientTape() as tape:
                out = model(X)
                lg = 0.5 * tf.square(X - out)                                   # Gaussian: squared error
                o = tf.clip_by_value(out, -10.0, 8.0)                           # output = log of the expected count
                lp = tf.exp(o) - Yraw * o                                       # Poisson negative log-likelihood (no constant)
                lb = tf.nn.softplus(out) - Yraw * out                           # binary cross-entropy on the logit
                fit = tf.reduce_mean(tf.reduce_sum(g_mask * lg + p_mask * lp + b_mask * lb, axis=1))
                reg = l1 * tf.reduce_sum(tf.abs(model.masked_W1())) + l2 * tf.reduce_sum(tf.square(model.W2))
                h, ok = acyclicity_logdet(model.adjacency(), s)
                loss = mu_t * (fit + reg) + h
            grads = tape.gradient(loss, model.params)
            return loss, fit, h, ok, grads

        for it in range(n_steps):
            loss, fit, h, ok, grads = step(mu_t)
            if not bool(ok):
                # the step left the region where log det is defined: go back and use a smaller step size
                for v, g in zip(model.params, good):
                    v.assign(g)
                cur_lr *= 0.5
                opt.learning_rate.assign(cur_lr)
                if cur_lr < 1e-6:
                    log(f'  stage {stage + 1}: step size got too small, stopping this stage early')
                    break
                continue
            opt.apply_gradients(zip(grads, model.params))
            if it % 200 == 0:
                good = [v.numpy().copy() for v in model.params]
        h_now, _ = acyclicity_logdet(model.adjacency(), s)
        log(f'  stage {stage + 1}: mu {mu:.0e}  s {s}  fit {float(fit):.3f}  h {float(h_now):.2e}  last lr {cur_lr:.1e}')
        mu *= mu_factor
    return model.adjacency().numpy()


if __name__ == '__main__':
    # python Dagma.py --synthetic --syn_csv synthetic_credit_clean.csv --syn_adj true_adjacency.csv
    import argparse, time
    from Dependency import slog
    import DagGnn
    p = argparse.ArgumentParser()
    p.add_argument('--syn_csv', default='synthetic_credit_clean.csv')
    p.add_argument('--syn_adj', default='true_adjacency.csv')
    p.add_argument('--seed', type=int, default=619)
    p.add_argument('--hidden', type=int, default=10)
    p.add_argument('--l1', type=float, default=0.02)
    p.add_argument('--steps', type=int, default=3000, help='steps per stage (the last stage gets twice as many)')
    p.add_argument('--mixed', action='store_true', help='use Poisson / binary losses for count / binary columns')
    p.add_argument('--out_dir', default='.')
    a = p.parse_args()

    raw, names, B_true = DagGnn.load_synthetic(a.syn_csv, a.syn_adj)
    X = slog(raw)
    X = ((X - X.mean(0)) / (X.std(0) + 1e-12)).astype(np.float32)
    age = names.index('age')
    allowed = np.ones((X.shape[1], X.shape[1]))
    allowed[:, age] = 0                                       # nothing can cause age
    print(f'synthetic data: {X.shape[0]} rows, {X.shape[1]} features, {int(B_true.sum())} true arrows')
    t0 = time.time()
    kinds = column_kinds(raw) if a.mixed else None
    if kinds:
        print('column losses:', dict(zip(names, kinds)))
    A = learn_dagma(X, allowed=allowed, hidden=a.hidden, l1=a.l1, seed=a.seed,
                    steps=(a.steps,) * 3 + (2 * a.steps,), kinds=kinds, raw=raw if a.mixed else None)
    print(f'time {time.time() - t0:.1f} s')
    np.save(f'{a.out_dir}/dagma_A_weighted.npy', A)
    for thr in (0.1, 0.2, 0.3, 0.4):
        B = DagGnn.binarize(A, thr)
        print(f'\nDAGMA, threshold {thr}: {DagGnn.graph_scores(B_true, B)}')
        print('\n'.join('  ' + e for e in DagGnn.edge_list(B, names, A)))