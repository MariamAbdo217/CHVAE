# Driver for the ORIGINAL C-CHVAE code (only version edits, see the "VERSION EDIT" comments).
# It calls the original functions with the same settings as code_tf2/run_baseline.py,
# then measures the counterfactuals that Sampling.sampling returns. No model logic lives here.
import io
import re
import sys
import time
import warnings

import numpy as np
from joblib import parallel_backend

import Helpers
import Sampling   # note: this import runs np.random.seed(619), as in the original

D = '../data/givme/'
EPOCHS, TEST_SIZE, BATCH_SIZE, K, DEGREE_ACTIVE = 5, 0.1, 100, 1, 1


class Tee(io.StringIO):
    # Prints to the screen AND keeps a copy, so we can read the per-epoch losses afterwards
    def write(self, s):
        sys.__stdout__.write(s)
        return super().write(s)


# ---------- 1. Data ----------
data, types_dict, _ = Helpers.read_data(D + 'give_me_x.csv', D + 'give_me_types.csv')
data_c, types_dict_c, _ = Helpers.read_data(D + 'give_me_x_c.csv', D + 'give_me_types_c.csv')
y = np.loadtxt(D + 'give_me_y.csv', delimiter=',').reshape(-1, 1)
n_input = data.shape[1] + data_c.shape[1]

# ---------- 2. Split + logistic regression (original function; fits run in parallel) ----------
t0 = time.time()
with warnings.catch_warnings(), parallel_backend('loky', n_jobs=-1):
    warnings.simplefilter('ignore')
    ncf, clf, out, _, grid = Helpers.Read_Split_Data(TEST_SIZE, 'RLinearR', data, data_c, y,
                                                     types_dict, types_dict_c, normalization=False)
time_clf = time.time() - t0
clf_acc = float(np.mean(clf.predict(out['test'][0]) == out['test'][1].ravel()))
print(f'[*] classifier C={grid.best_params_["C"]:.4g}, test accuracy {clf_acc:.4f}, {ncf} points need a CF')

# ---------- 3. Original training + search (one call, as in the original) ----------
settings = (f'--epochs {EPOCHS} --batch_size {BATCH_SIZE} --train 1 --display 1 '
            f'--dim_latent_z 2 --dim_latent_s 3 --dim_latent_y 5 '
            f'--types_file {D}give_me_types.csv --types_file_c {D}give_me_types_c.csv '
            f'--search_samples 1000 --step_size 0.5 --norm_latent_space 2')
n_samples_train = out['training'][1].shape[0]
n_batches_train = n_samples_train // BATCH_SIZE

log = Tee()
old_stdout, sys.stdout = sys.stdout, log
t0 = time.time()
try:
    cf = Sampling.sampling(settings, types_dict, types_dict_c, out, ncf, clf,
                           n_batches_train, n_samples_train, K, n_input, DEGREE_ACTIVE)
finally:
    sys.stdout = old_stdout
time_total = time.time() - t0

# Training time = time printed in the last epoch line (the original prints elapsed time)
epochs = re.findall(r'Epoch: \[\s*(\d+)\]\s+time: ([\d.]+), train_loglik: ([-\d.]+), KL_z: ([-\d.]+), '
                    r'KL_s: ([-\d.]+), ELBO: ([-\d.]+)', log.getvalue())
time_train = float(epochs[-1][1]) if epochs else float('nan')

# ---------- 4. Metrics (same definitions as code_tf2/run_baseline.py) ----------
originals = out['test_counter'][0]
first_cf = np.asarray(cf, dtype=float)[:, 0, :]
valid = clf.predict(first_cf) == 0
diff = first_cf[valid] - originals[valid]
l1, l2 = np.abs(diff).sum(1), np.sqrt((diff ** 2).sum(1))
_, scaler = Helpers.standardize(out['test_counter'][1])
n_c = data_c.shape[1]
l1_std = np.abs(scaler.transform(first_cf[valid, n_c:]) - scaler.transform(originals[valid, n_c:])).sum(1)

lines = ['ORIGINAL C-CHVAE code (version edits only) on Give Me Some Credit', '=' * 60,
         f'settings: epochs {EPOCHS}, test_size {TEST_SIZE}, batch {BATCH_SIZE}, k {K}, '
         f'degree_active {DEGREE_ACTIVE}, normalization False, z 2, s 3, y 5, lr 1e-3 (Graph default)',
         f'classifier: C = {grid.best_params_["C"]:.4g}, test accuracy {clf_acc:.4f}',
         f'test points needing a counterfactual: {ncf}', '',
         f'validity: {valid.mean():.4f}', f'coverage: {valid.mean():.4f} (k = 1)',
         f'average L1 distance (raw units): {l1.mean():.4f}   (median {np.median(l1):.4f})',
         f'average L2 distance (raw units): {l2.mean():.4f}   (median {np.median(l2):.4f})',
         f'average L1 distance (standardized free features): {l1_std.mean():.4f}',
         f'counterfactuals with a negative free feature: {int((first_cf[:, n_c:] < 0).any(1).sum())}', '',
         'training per epoch (as printed by the original print_loss):']
lines += [f'  epoch {e}  train_loglik {ll}  KL_z {kz}  KL_s {ks}  ELBO {el}' for e, _, ll, kz, ks, el in epochs]
lines += ['', f'time: classifier {time_clf:.1f} s, training {time_train:.1f} s, '
              f'search {time_total - time_train:.1f} s (training + search {time_total:.1f} s)']

report = '\n'.join(lines)
print('\n' + report)
with open('results_original.txt', 'w') as f:
    f.write(report + '\n')
np.savetxt('counterfactuals_original.csv', np.c_[originals, first_cf], delimiter=',', fmt='%.6g',
           header=','.join([f'orig_{i}' for i in range(n_input)] + [f'cf_{i}' for i in range(n_input)]),
           comments='')
