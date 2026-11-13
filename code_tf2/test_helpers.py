import numpy as np
import tensorflow as tf
import Helpers

d = "../data/givme/"

# Load the data and the types, like in test_data.py
data, types_dict, _ = Helpers.read_data(d + "give_me_x.csv", d + "give_me_types.csv")

# Take the first 1000 rows and split them into one array per feature
batch = Helpers.next_batch(data, types_dict, 1000, 0)
batch = [tf.constant(b, dtype=tf.float32) for b in batch]   # numpy -> TensorFlow tensors

X_list, norm_params, X_noisy = Helpers.batch_normalization(batch, types_dict)

# For each feature, print its type, shape, and the mean/std after normalizing
for i, (t, x) in enumerate(zip(types_dict, X_list)):
    x = x.numpy()
    print(i, t['type'].ljust(8), x.shape, "mean", round(float(x.mean()), 3), "std", round(float(x.std()), 3))

print("noisy list length:", len(X_noisy), "of", len(types_dict), "features")

# compute_cdf: uses np.histogram(density=True) now ('normed' was removed from numpy)
raw = np.random.RandomState(0).rand(50, 2)
edges, cdf = Helpers.compute_cdf(raw)
print("compute_cdf: shape", cdf.shape, "| ends at 1:", np.allclose(cdf[-1], 1.0),
      "| never goes down:", bool(np.all(np.diff(cdf, axis=0) >= -1e-12)))
