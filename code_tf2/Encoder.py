# =====================================================================================
# Encoder.py: the ENCODER of the C-CHVAE (squeezes a person into a short code)
# -------------------------------------------------------------------------------------
# What it does:
#   Takes one person (8 changeable features + age and dependents) and finds:
#   1. q_s  : which of 3 groups (clusters) the person belongs to.
#   2. q_z  : the person's spot on the "map", a code z of 2 numbers.
#             Each feature makes its own guess of the spot; the guesses are combined,
#             and confident guesses count more.
#   3. p_z  : the centre of each group on the map (used in the training score to keep
#             the map tidy).
#   Training uses randomness (random group pick, random wiggle around the spot);
#   test time uses none (best group, exact centre of the spot).
#
# Its role in the project:
#   CCHVAE.py creates one ConditionalEncoder and calls q_s, q_z and p_z.
#   The search in Sampling.py starts from the z this encoder gives each rejected person.
#   make_dense is also used by Decoder.py to build its layers.
# =====================================================================================
import tensorflow as tf


def make_dense(units, name):
    # A Dense layer = one linear layer: output = input @ weights + bias.
    # Weights start as small random numbers (std 0.05), like the original code.
    return tf.keras.layers.Dense(
        units, activation=None,
        kernel_initializer=tf.keras.initializers.RandomNormal(stddev=0.05),
        name=name)


class ConditionalEncoder(tf.keras.layers.Layer):
    # Holds every layer of the encoder, so training and test time share weights.

    def __init__(self, n_features, z_dim, s_dim):
        super().__init__()
        self.z_dim = z_dim
        self.s_dim = s_dim
        # q(s|x): one layer that gives the scores for the s categories
        self.s_layer = make_dense(s_dim, 'enc_s')
        # q(z|s,x): for EACH feature, one layer for the mean and one for the log-variance
        self.mean_layers = [make_dense(z_dim, f'mean_enc_z{i}') for i in range(n_features)]
        self.logvar_layers = [make_dense(z_dim, f'logvar_enc_z{i}') for i in range(n_features)]
        # p(z|s): the prior mean (used in the KL loss)
        self.prior_mean_layer = make_dense(z_dim, 'mean_dec_z')

    def q_s(self, X, X_c, tau, sample=True):
        # X: all free features joined, X_c: all conditioning features joined
        log_pi = self.s_layer(tf.concat([X, X_c], 1))   # scores for each s category
        if sample:
            # Training: Gumbel-softmax = a smooth, differentiable way to pick a random category.
            # tau is the "temperature": small tau gives nearly one-hot picks.
            u = tf.random.uniform(tf.shape(log_pi))
            gumbel = -tf.math.log(-tf.math.log(u))
            s = tf.nn.softmax((log_pi + gumbel) / tau)
        else:
            # Test time: no randomness, take the best category as a one-hot vector
            s = tf.one_hot(tf.argmax(log_pi, 1), depth=self.s_dim)
        return s, log_pi

    def q_z(self, X_list, X_c, s, sample=True):
        means, logvars = [], []
        for i, x in enumerate(X_list):
            # Every feature "votes" for a Gaussian over z, using its own value, s and X_c
            inp = tf.concat([x, s, X_c], 1)
            means.append(self.mean_layers[i](inp))
            logvars.append(self.logvar_layers[i](inp))

        # Add the prior as one more "vote": mean 0, log-variance 0 (a standard Normal)
        n = tf.shape(s)[0]
        means.append(tf.zeros([n, self.z_dim]))
        logvars.append(tf.zeros([n, self.z_dim]))
        means = tf.stack(means)       # shape (features + 1, rows, z_dim)
        logvars = tf.stack(logvars)

        # Combine all votes by multiplying the Gaussians (the formulas for that product):
        log_var_joint = -tf.reduce_logsumexp(-logvars, axis=0)
        mean_joint = tf.exp(log_var_joint) * tf.reduce_sum(means * tf.exp(-logvars), axis=0)

        if sample:
            # Reparameterization trick: z = mean + std * random noise
            eps = tf.random.normal(tf.shape(mean_joint))
            z = mean_joint + tf.exp(log_var_joint / 2) * eps
        else:
            z = mean_joint   # test time: use the mean, no noise
        return z, [mean_joint, log_var_joint]

    def p_z(self, s):
        # Prior over z given s: a Normal with a learned mean and log-variance fixed at 0
        mean_pz = self.prior_mean_layer(s)
        log_var_pz = tf.zeros_like(mean_pz)
        return mean_pz, log_var_pz