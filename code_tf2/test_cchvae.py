import numpy as np
import tensorflow as tf
import Helpers
from CCHVAE import CCHVAE

np.random.seed(0)
tf.random.set_seed(0)
d = "../data/givme/"
data, types_list, _ = Helpers.read_data(d + "give_me_x.csv", d + "give_me_types.csv")
data_c, types_list_c, _ = Helpers.read_data(d + "give_me_x_c.csv", d + "give_me_types_c.csv")
data, data_c = data[:5000], data_c[:5000]   # small subset so the test is quick

model = CCHVAE(types_list, types_list_c, z_dim=2, y_dim=5, s_dim=3, learning_rate=1e-3)
batch_size = 100
n_batches = data.shape[0] // batch_size


def to_tensors(lst):
    return [tf.constant(b, tf.float32) for b in lst]


# ---------- Test 1: the loss goes down ----------
losses = []
for epoch in range(5):
    tau = np.max([1.0 - 0.001 * epoch, 1e-3])   # Gumbel-softmax temperature schedule (original)
    perm = np.random.permutation(data.shape[0])
    x, xc = data[perm], data_c[perm]
    total = 0.0
    for i in range(n_batches):
        batch = to_tensors(Helpers.next_batch(x, types_list, batch_size, i))
        batch_c = to_tensors(Helpers.next_batch(xc, types_list_c, batch_size, i))
        loss, rec, kl_z, kl_s = model.train_step(batch, batch_c, tf.constant(tau, tf.float32))
        total += float(loss)
    losses.append(total / n_batches)
    print(f"epoch {epoch}  tau {tau:.3f}  mean loss (-ELBO) {losses[-1]:.3f}")
print("loss went down:", losses[-1] < losses[0])

# ---------- Test 2: test time gives the same s, z and theta twice ----------
batch = Helpers.next_batch(data, types_list, 300, 0)
batch_c = Helpers.next_batch(data_c, types_list_c, 300, 0)
out1, out2 = model.test_time(batch, batch_c), model.test_time(batch, batch_c)
flat = lambda th: np.concatenate([np.concatenate([p.numpy() for p in t], 1) if isinstance(t, list) else t.numpy()
                                  for t in th], 1)
print("test-time s, z, theta identical twice:",
      np.array_equal(out1['s'], out2['s']) and np.array_equal(out1['z'], out2['z'])
      and np.array_equal(flat(out1['theta']), flat(out2['theta'])))

# ---------- Test 3: perturbed decoder with the test-time z gives the test-time theta ----------
print("perturbed_decoder(z) == test-time theta:",
      np.allclose(flat(model.perturbed_decoder(out1['z'])), flat(out1['theta'])))

# ---------- Test 4: size of the model ----------
print("trainable parameters:", model.n_trainable_params())

# ---------- Test 5: conditioning normalization, types_list (original) vs types_list_c (port) ----------
bc = to_tensors(batch_c)
Xc_orig, _, _ = Helpers.batch_normalization(bc, types_list)      # the original uses the FREE types
Xc_port, _, _ = Helpers.batch_normalization(bc, types_list_c)    # the port uses the conditioning types
print("free types used on conditioning columns:", [t['type'] for t in types_list[:len(types_list_c)]],
      "| conditioning types:", [t['type'] for t in types_list_c])
print("conditioning normalization identical:",
      all(np.array_equal(a.numpy(), b.numpy()) for a, b in zip(Xc_orig, Xc_port)))
