import numpy as np
import tensorflow as tf
import Evaluation

np.random.seed(0)
N, z_dim, s_dim = 5, 2, 3

# Fake encoder/prior outputs
log_pi = np.random.randn(N, s_dim).astype(np.float32)
mean_q, logvar_q = np.random.randn(N, z_dim).astype(np.float32), np.random.randn(N, z_dim).astype(np.float32)
mean_p, logvar_p = np.random.randn(N, z_dim).astype(np.float32), np.zeros((N, z_dim), np.float32)
log_p_x = [np.random.randn(N).astype(np.float32) for _ in range(3)]   # 3 features

q_params = {'s': tf.constant(log_pi), 'z': [tf.constant(mean_q), tf.constant(logvar_q)]}
p_params = {'z': [tf.constant(mean_p), tf.constant(logvar_p)]}
ELBO, rec, KL_z, KL_s = Evaluation.cost_function([tf.constant(v) for v in log_p_x],
                                                 p_params, q_params, None, z_dim, None, s_dim)

# ---------- Test 1: KL_s by hand: sum pi*log(pi) + log(s_dim) ----------
pi = np.exp(log_pi) / np.exp(log_pi).sum(1, keepdims=True)
kl_s_np = (pi * np.log(pi)).sum(1) + np.log(s_dim)
print("KL_s matches numpy:", np.allclose(KL_s.numpy(), kl_s_np, atol=1e-5))

# ---------- Test 2: KL_z by hand, Gaussian KL formula ----------
var_q, var_p = np.exp(logvar_q), np.exp(logvar_p)
kl_z_np = 0.5 * (var_q / var_p + (mean_p - mean_q) ** 2 / var_p - 1 + logvar_p - logvar_q).sum(1)
print("KL_z matches numpy:", np.allclose(KL_z.numpy(), kl_z_np, atol=1e-5))

# ---------- Test 3: ELBO = mean(1.20 * reconstruction - KL_z - KL_s) ----------
elbo_np = np.mean(Evaluation.RECONSTRUCTION_WEIGHT * np.sum(log_p_x, 0) - kl_z_np - kl_s_np)
print("ELBO matches numpy:", np.isclose(ELBO.numpy(), elbo_np, atol=1e-4),
      "| RECONSTRUCTION_WEIGHT =", Evaluation.RECONSTRUCTION_WEIGHT)

# ---------- Test 4: KL is 0 when q equals p ----------
_, _, kl0, _ = Evaluation.cost_function(log_p_x, {'z': [tf.constant(mean_q), tf.constant(logvar_q)]},
                                        q_params, None, z_dim, None, s_dim)
print("KL_z is 0 when q == p:", np.allclose(kl0.numpy(), 0, atol=1e-5))

# ---------- Test 5: kl_z_diff ----------
# degree_active huge -> every dimension active -> no difference between the two KLs
delta, kl_approx, kl, index = Evaluation.kl_z_diff(p_params, q_params, 1e9, z_dim)
print("kl_z_diff, all dims active: delta =", float(delta), "| index all True:", bool(np.all(index)))
# degree_active tiny -> no dimension active -> approximate KL is 0, delta is 1
delta, kl_approx, kl, index = Evaluation.kl_z_diff(p_params, q_params, 1e-9, z_dim)
print("kl_z_diff, no dims active : delta =", float(delta), "| kl_approx =", float(kl_approx))

# ---------- Test 6: loglik_evaluation_test accepts tensors and gives numpy samples ----------
types = [{'type': 'pos', 'dim': '1'}, {'type': 'count', 'dim': '1'}]
theta = [[tf.zeros((N, 1)), tf.zeros((N, 1))], tf.zeros((N, 1))]
norm = [[tf.constant([1.0]), tf.constant([0.5])], [tf.constant([1.0]), tf.constant([0.5])]]
samples, params = Evaluation.loglik_evaluation_test([None, None], theta, norm, types)
print("test-time samples:", [type(s).__name__ + str(s.shape) for s in samples])
