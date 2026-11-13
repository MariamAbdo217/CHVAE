import numpy as np
import tensorflow as tf
from scipy.stats import norm, poisson
from scipy.special import log_softmax
import Loglik

np.random.seed(0)
N = 4   # 4 fake people


def softplus(x):
    return np.log1p(np.exp(x))   # same function as tf.nn.softplus, in numpy


# ---------- Test 1: real feature (Normal distribution) ----------
data = np.random.randn(N, 1).astype(np.float32)
raw_mean = np.random.randn(N, 1).astype(np.float32)
raw_var = np.random.randn(N, 1).astype(np.float32)
# Pretend the real data has mean 2 and variance 4
norm_params = [tf.constant([2.0]), tf.constant([4.0])]

out = Loglik.loglik_real(tf.constant(data), {'dim': 1},
                         [tf.constant(raw_mean), tf.constant(raw_var)],
                         norm_params)

# Do the same steps by hand in numpy, then use scipy's Normal formula
est_var = np.clip(softplus(raw_var), 1e-6, 1.0)
mean = 2.0 * raw_mean + 2.0      # sqrt(4) * raw_mean + 2
var = 4.0 * est_var              # 4 * est_var
expected = norm.logpdf(data, mean, np.sqrt(var)).sum(axis=1)

print("real  matches scipy:", np.allclose(out['log_p_x'].numpy(), expected, atol=1e-4))
print("real  sample shape :", out['samples'].shape)

# ---------- Test 2: categorical feature ----------
logits = np.random.randn(N, 3).astype(np.float32)
labels = np.eye(3)[[0, 2, 1, 0]].astype(np.float32)   # true category per person, one-hot

out = Loglik.loglik_cat(tf.constant(labels), {'dim': 3}, tf.constant(logits),
                        None)
expected = (log_softmax(logits, axis=1) * labels).sum(axis=1)

print("cat   matches scipy:", np.allclose(out['log_p_x'].numpy(), expected, atol=1e-4))
print("cat   sample shape :", out['samples'].shape)

# ---------- Test 3: count feature (Poisson) ----------
raw = np.random.randn(N, 1).astype(np.float32)
lam = np.clip(softplus(raw), 1e-6, 1e20)

# 3a. Counts 0 and 1 only: TensorFlow's estimate is exact here, so scipy should match
data = np.array([[0], [1], [0], [1]], dtype=np.float32)
out = Loglik.loglik_count(tf.constant(data), {'dim': 1}, tf.constant(raw),
                          None)
expected = poisson.logpmf(data, lam).sum(axis=1)
print("count (0 and 1 only) matches scipy:", np.allclose(out['log_p_x'].numpy(), expected, atol=1e-4))

# 3b. Bigger counts: compare with the Stirling formula written by hand in numpy
data = np.array([[0], [3], [1], [5]], dtype=np.float32)
out = Loglik.loglik_count(tf.constant(data), {'dim': 1}, tf.constant(raw),
                          None)
t = data
# Stirling estimate of log(t!), used only when t > 1 (otherwise 0)
stirling = np.where(t > 1, t * np.log(np.maximum(t, 1)) - t + 0.5 * np.log(2 * np.pi * np.maximum(t, 1)), 0.0)
# loss = lambda - t*log(lambda) + stirling, and log_p_x is minus the loss
expected = -(lam - t * np.log(lam) + stirling).sum(axis=1)
print("count (Stirling formula) matches:", np.allclose(out['log_p_x'].numpy(), expected, atol=1e-4))
print("count sample shape:", out['samples'].shape)

# ---------- Test 4: pos feature (Log-normal) ----------
data = np.array([[0.], [2.], [5.], [10.]], dtype=np.float32)
raw_mean = np.random.randn(N, 1).astype(np.float32)
raw_var = np.random.randn(N, 1).astype(np.float32)
# Pretend log(1 + data) has mean 1.0 and variance 0.5
norm_params = [tf.constant([1.0]), tf.constant([0.5])]

out = Loglik.loglik_pos(tf.constant(data), {'dim': 1},
                        [tf.constant(raw_mean), tf.constant(raw_var)],
                        norm_params)

data_log = np.log1p(data)                          # log(1 + x), same as the function does
est_var = np.clip(softplus(raw_var), 1e-6, 1.0)
mean = np.sqrt(0.5) * raw_mean + 1.0
var = 0.5 * est_var
# Normal formula on the logged data, minus the sum of the logged data (as in the original code)
expected = norm.logpdf(data_log, mean, np.sqrt(var)).sum(axis=1) - data_log.sum(axis=1)
print("pos   matches scipy:", np.allclose(out['log_p_x'].numpy(), expected, atol=1e-4))