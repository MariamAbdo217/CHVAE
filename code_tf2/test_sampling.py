import numpy as np
import tensorflow as tf
from sklearn.linear_model import LogisticRegression
import Helpers
import Sampling
from CCHVAE import CCHVAE

np.random.seed(619)
tf.random.set_seed(619)
d = "../data/givme/"
data, types_list, _ = Helpers.read_data(d + "give_me_x.csv", d + "give_me_types.csv")
data_c, types_list_c, _ = Helpers.read_data(d + "give_me_x_c.csv", d + "give_me_types_c.csv")
y = np.loadtxt(d + "give_me_y.csv", delimiter=",")

# Small hand-made split: 4000 rows to train, 10 test rows to search for
x_tr, xc_tr, y_tr = data[:4000], data_c[:4000], y[:4000]
x_te, xc_te = data[4000:4010], data_c[4000:4010]
out = {'training': [None, x_tr, xc_tr, y_tr], 'test_counter': [None, x_te, xc_te, None]}
n_input = data.shape[1] + data_c.shape[1]

# ---------- Test 1: training loop runs and the loss goes down ----------
model = CCHVAE(types_list, types_list_c, z_dim=2, y_dim=5, s_dim=3)
history = Sampling.train_cchvae(model, out, types_list, types_list_c, batch_size=100, epochs=3)
print("losses per epoch:", [round(h['loss'], 3) for h in history])


class AlwaysYes:
    # Fake classifier: accepts everybody (predicts class 0)
    def predict(self, x):
        return np.zeros(len(x), dtype=int)


class AlwaysNo:
    # Fake classifier: rejects everybody (predicts class 1) -> the search must give up
    def predict(self, x):
        return np.ones(len(x), dtype=int)


# ---------- Test 2: easy classifier, k = 2 -> every point gets 2 counterfactuals ----------
cf, info = Sampling.counterfactual_search(model, out, types_list, types_list_c, AlwaysYes(), k=2,
                                          n_input=n_input, degree_active=1, search_samples=200)
print("AlwaysYes: shape", cf.shape, "| found all:", bool(info['found'].all()), "| steps:", info['steps'])
print("conditioning columns kept unchanged:", np.allclose(cf[:, 0, :2], xc_te))

# ---------- Test 3: impossible classifier -> gives up after max_step, no crash, NaN output ----------
cf, info = Sampling.counterfactual_search(model, out, types_list, types_list_c, AlwaysNo(), k=1,
                                          n_input=n_input, degree_active=1, search_samples=50, max_step=5)
print("AlwaysNo : shape", cf.shape, "| found:", info['found'].sum(), "| all NaN:", bool(np.isnan(cf).all()))

# ---------- Test 4: real logistic regression ----------
clf = LogisticRegression(max_iter=1000).fit(np.c_[xc_tr, x_tr], y_tr)
cf, info = Sampling.counterfactual_search(model, out, types_list, types_list_c, clf, k=1,
                                          n_input=n_input, degree_active=1, search_samples=200, max_step=50)
ok = info['found']
print("LogReg   : found", ok.sum(), "of", len(ok), "| classifier says 0 for all found:",
      bool(np.all(clf.predict(cf[ok, 0, :]) == 0)))

# ---------- Test 5: degree_active != 1 runs (uses only active latent dimensions) ----------
cf, info = Sampling.counterfactual_search(model, out, types_list, types_list_c, AlwaysYes(), k=1,
                                          n_input=n_input, degree_active=0.95, search_samples=50)
print("degree_active=0.95 runs, found:", info['found'].sum())

# ---------- Test 6: dependency-aware selection (filter / rank) ----------
from Dependency import DependencyScorer
scorer = DependencyScorer(xc_tr[:3500], x_tr[:3500], xc_tr[3500:], x_tr[3500:], quantile=0.95)
runs = {}
for mode in ['none', 'filter', 'rank']:
    np.random.seed(5)                         # same random darts for every mode
    runs[mode] = Sampling.counterfactual_search(model, out, types_list, types_list_c, clf, k=1, n_input=n_input,
                                                degree_active=1, search_samples=200, max_step=50,
                                                dependency=scorer, dep_mode=mode)
np.random.seed(5)
plain, _ = Sampling.counterfactual_search(model, out, types_list, types_list_c, clf, k=1, n_input=n_input,
                                          degree_active=1, search_samples=200, max_step=50)
print("mode 'none' identical to the original search:", np.array_equal(plain, runs['none'][0], equal_nan=True))
for mode, (cf, info) in runs.items():
    ok = info['found']
    s = scorer.score(cf[ok, 0, :2], cf[ok, 0, 2:])
    print(f"{mode:6s}: found {ok.sum()}/{len(ok)} | mean dependency score {s.mean():.3f} | "
          f"all pass line: {bool(np.all(s <= scorer.threshold))} | approved kept {info['n_kept']}/{info['n_approved']}")
try:
    Sampling.counterfactual_search(model, out, types_list, types_list_c, clf, 1, n_input, 1, dep_mode='typo')
except ValueError as e:
    print("bad mode refused:", e)
