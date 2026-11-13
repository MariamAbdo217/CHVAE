import time
import numpy as np
import Helpers
from Dependency import DirectLiNGAM, DependencyScorer, slog

rng = np.random.RandomState(0)
n = 5000

# ---------- Test 1: synthetic data with a KNOWN graph ----------
# True graph:  a -> b,  a -> c,  b -> c,  d independent.  Noise is uniform (not bell-shaped).
a = rng.uniform(-1, 1, n)
b = 1.5 * a + rng.uniform(-1, 1, n)
c = -1.0 * b + 0.8 * a + rng.uniform(-1, 1, n)
d = rng.uniform(-1, 1, n)
# Give the columns in a scrambled order, so the method cannot just read the order off
X = np.c_[c, d, a, b]
names = ['c', 'd', 'a', 'b']
model = DirectLiNGAM().fit(X)
order = [names[i] for i in model.causal_order_]
print("learned causal order:", order, "(a must come before b, and b before c)")
B = model.adjacency_matrix_
print("learned arrows:")
for j in range(4):
    for k in np.nonzero(B[j])[0]:
        print(f"   {names[k]} -> {names[j]}  weight {B[j, k]:+.2f}")
print("expected: a -> b (+1.50), a -> c (+0.80), b -> c (-1.00), nothing touches d")

# ---------- Test 2: forcing features to come first ----------
model = DirectLiNGAM(first=[0]).fit(X)       # pretend 'c' is immutable -> must be first
print("with c forced first, order:", [names[i] for i in model.causal_order_])

# ---------- Test 3: GMSC graph, learned on 20,000 rows ----------
d = "../data/givme/"
x, _, _ = Helpers.read_data(d + "give_me_x.csv", d + "give_me_types.csv")
xc, _, _ = Helpers.read_data(d + "give_me_x_c.csv", d + "give_me_types_c.csv")
idx = rng.permutation(len(x))
tr, va, te = idx[:20000], idx[20000:25000], idx[25000:30000]
t0 = time.time()
scorer = DependencyScorer(xc[tr], x[tr], xc[va], x[va], quantile=0.95)
print(f"\nGMSC graph learned in {time.time() - t0:.1f} s")
gmsc_names = ['age', 'Dependents', 'RevolvingUtil', 'Late30-59', 'DebtRatio', 'Income',
              'OpenLines', 'Late90', 'RealEstate', 'Late60-89']
print("causal order:", [gmsc_names[i] for i in scorer.lingam.causal_order_])
print("arrows:")
for e in scorer.edges(gmsc_names):
    print("  ", e)
print("checked features:", [gmsc_names[j] for j in scorer.targets], "| pass line:", round(scorer.threshold, 3))

# ---------- Test 4: about 95% of NEW real people pass; breaking a relationship fails ----------
print("pass rate on 5,000 unseen real people:", scorer.passes(xc[te], x[te]).mean().round(3))
broken = x[te].copy()
broken[:, 7] = 0                # Late60-89 = 0
broken[:, 5] = 20               # Late90 = 20 times, without any shorter delays
print("pass rate after breaking late-payment pattern:", scorer.passes(xc[te], broken).mean().round(3))
