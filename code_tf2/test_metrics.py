import numpy as np
from run_baseline import sparsity_changed, plausibility_ok

types = [{'type': 'pos', 'dim': '1'}, {'type': 'count', 'dim': '1'}]
train = np.array([[0.0, 0], [10.0, 5], [5.0, 2], [5.0, 3]])     # std of column 0 is about 3.5

# ---------- Test 1: sparsity ----------
orig = np.array([[5.0, 2], [5.0, 2]])
cf = np.array([[5.1, 2],     # tiny move of the continuous feature (< 0.05 * std) -> unchanged
               [7.0, 3]])    # big move + count changed by 1 -> both changed
changed = sparsity_changed(orig, cf, types, train, tol=0.05)
print("sparsity, changed per row:", changed.sum(1), "(expected [0 2])")

# ---------- Test 2: plausibility ----------
cf = np.array([[5.0, 2],     # fine
               [-1.0, 2],    # below the training minimum 0
               [5.0, 2.5],   # count is not a whole number
               [5.0, 9]])    # count above the training maximum 5
print("plausibility, all ok per row:", plausibility_ok(cf, types, train).all(1), "(expected [T F F F])")
