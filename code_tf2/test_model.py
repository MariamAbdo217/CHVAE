import numpy as np
import tensorflow as tf
import Helpers
from Encoder import ConditionalEncoder
from Decoder import Decoder

tf.random.set_seed(0)
d = "../data/givme/"
z_dim, s_dim, y_dim = 2, 3, 5

# Load 200 rows of free and conditioning features, normalize them like the model does
data, types_list, _ = Helpers.read_data(d + "give_me_x.csv", d + "give_me_types.csv")
data_c, types_list_c, _ = Helpers.read_data(d + "give_me_x_c.csv", d + "give_me_types_c.csv")
batch = [tf.constant(b, tf.float32) for b in Helpers.next_batch(data, types_list, 200, 0)]
batch_c = [tf.constant(b, tf.float32) for b in Helpers.next_batch(data_c, types_list_c, 200, 0)]
X_list, _, _ = Helpers.batch_normalization(batch, types_list)
X_list_c, _, _ = Helpers.batch_normalization(batch_c, types_list_c)
X, X_c = tf.concat(X_list, 1), tf.concat(X_list_c, 1)

enc = ConditionalEncoder(len(types_list), z_dim, s_dim)
dec = Decoder(types_list, [y_dim] * len(types_list))

# ---------- Test 1: shapes ----------
s, log_pi = enc.q_s(X, X_c, tau=1.0, sample=True)
z, (mean_z, logvar_z) = enc.q_z(X_list, X_c, s, sample=True)
theta = dec(z)
print("s shape:", s.shape, "| z shape:", z.shape, "| theta entries:", len(theta))
print("theta[0] (pos) has", len(theta[0]), "parts of shape", theta[0][0].shape,
      "| theta[1] (count) shape", theta[1].shape)

# ---------- Test 2: test time is deterministic ----------
def test_time():
    s, _ = enc.q_s(X, X_c, tau=1e-3, sample=False)
    z, _ = enc.q_z(X_list, X_c, s, sample=False)
    return s.numpy(), z.numpy(), [t.numpy() if not isinstance(t, list) else t[0].numpy() for t in dec(z)]

s1, z1, th1 = test_time()
s2, z2, th2 = test_time()
same = np.array_equal(s1, s2) and np.array_equal(z1, z2) and all(np.array_equal(a, b) for a, b in zip(th1, th2))
print("test-time encoder+decoder give the same output twice:", same)
print("test-time s is one-hot:", bool(np.all(s1.sum(1) == 1)))

# ---------- Test 3: training mode is random (Gumbel noise + reparameterization) ----------
za, _ = enc.q_z(X_list, X_c, enc.q_s(X, X_c, 1.0)[0])
zb, _ = enc.q_z(X_list, X_c, enc.q_s(X, X_c, 1.0)[0])
print("training-mode z differs between calls:", not np.allclose(za.numpy(), zb.numpy()))

# ---------- Test 4: weights are shared (calling again creates no new weights) ----------
# Keras creates a layer's weights on its first call, so call every part once first
enc.p_z(s)
n_before = len(enc.trainable_weights) + len(dec.trainable_weights)
enc.p_z(s); dec(z); test_time()
n_after = len(enc.trainable_weights) + len(dec.trainable_weights)
print("weight tensors before/after extra calls:", n_before, n_after, "| shared:", n_before == n_after)
