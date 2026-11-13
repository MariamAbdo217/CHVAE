import numpy as np
import tensorflow as tf
import Loglik

# The original code multiplies the reconstruction term by 1.20 (a plain ELBO would use 1.0).
# Kept as in the original; change it here if you want the standard ELBO.
RECONSTRUCTION_WEIGHT = 1.20


def loglik_evaluation(batch_data_list, types_list, theta, normalization_params):
    # For every feature: log-probability of the real data under the decoder's distribution,
    # plus one random sample and the distribution parameters.
    log_p_x = []
    samples_x = []
    params_x = []

    for i, d in enumerate(batch_data_list):
        # Pick the right likelihood for this feature's type (loglik_pos, loglik_count, ...)
        loglik_function = getattr(Loglik, 'loglik_' + types_list[i]['type'])
        out = loglik_function(d, types_list[i], theta[i], normalization_params[i])

        log_p_x.append(out['log_p_x'])
        samples_x.append(out['samples'])
        params_x.append(out['params'])

    return log_p_x, samples_x, params_x


def _to_numpy(x):
    # Turn a tensor, or a list of tensors, into numpy arrays
    if isinstance(x, (list, tuple)):
        return [_to_numpy(v) for v in x]
    return np.asarray(x)


def loglik_evaluation_test(batch_data_list, theta, normalization_params, list_type):
    # Numpy version used in the counterfactual search: only samples, no log-probabilities.
    # batch_data_list is only used to know how many features there are (as in the original).
    samples_x_perturbed = []
    params_x_perturbed = []

    for i, d in enumerate(batch_data_list):
        loglik_function = getattr(Loglik, 'loglik_test_' + list_type[i]['type'])
        out = loglik_function(_to_numpy(theta[i]), _to_numpy(normalization_params[i]), list_type[i])

        samples_x_perturbed.append(out['samples'])
        params_x_perturbed.append(out['params'])

    return samples_x_perturbed, params_x_perturbed


def cost_function(log_p_x, p_params, q_params, types_list, z_dim, y_dim, s_dim):
    # KL(q(s|x) || p(s)): how far the encoder's category probabilities are from uniform
    log_pi = q_params['s']
    pi_param = tf.nn.softmax(log_pi)
    KL_s = -tf.nn.softmax_cross_entropy_with_logits(logits=log_pi, labels=pi_param) + tf.math.log(float(s_dim))

    # KL(q(z|s,x) || p(z|s)): distance between two Gaussians (closed-form formula)
    mean_pz, log_var_pz = p_params['z']
    mean_qz, log_var_qz = q_params['z']
    KL_z = -0.5 * z_dim + 0.5 * tf.reduce_sum(
        tf.exp(log_var_qz - log_var_pz) + tf.square(mean_pz - mean_qz) / tf.exp(log_var_pz) - log_var_qz + log_var_pz,
        1)

    # Reconstruction: sum of the log-probabilities over all features (one value per row)
    loss_reconstruction = tf.reduce_sum(log_p_x, 0)

    # ELBO, averaged over the rows of the batch
    ELBO = tf.reduce_mean(RECONSTRUCTION_WEIGHT * loss_reconstruction - (KL_z + KL_s), 0)

    return ELBO, loss_reconstruction, KL_z, KL_s


def kl_z_diff(p_params, q_params, degree_active, z_dim):
    # Checks how much of the KL comes from the "active" latent dimensions.
    # A dimension is active if its average encoder variance is below degree_active.
    mean_pz, log_var_pz = p_params['z']
    mean_qz, log_var_qz = q_params['z']
    n_rows = tf.shape(mean_qz)[0]   # replaces the old batch_size placeholder

    ones = tf.ones([n_rows, z_dim])
    # True for active dimensions (same pattern repeated on every row)
    index = tf.greater(degree_active * ones, tf.reduce_mean(tf.exp(log_var_qz), 0))

    # Keep only the active dimensions
    mean_qz_approx = tf.reshape(tf.boolean_mask(mean_qz, index), [n_rows, -1])
    mean_pz_approx = tf.reshape(tf.boolean_mask(mean_pz, index), [n_rows, -1])
    log_var_qz_approx = tf.reshape(tf.boolean_mask(log_var_qz, index), [n_rows, -1])
    log_var_pz_approx = tf.reshape(tf.boolean_mask(log_var_pz, index), [n_rows, -1])

    # KL using only active dimensions vs. KL using all dimensions (same formula as above, without -0.5*z_dim)
    kl_approx = tf.reduce_mean(tf.reduce_sum(tf.exp(log_var_qz_approx - log_var_pz_approx) + tf.square(mean_pz_approx - mean_qz_approx) / tf.exp(log_var_pz_approx) - log_var_qz_approx + log_var_pz_approx, 1), 0)
    kl = tf.reduce_mean(tf.reduce_sum(tf.exp(log_var_qz - log_var_pz) + tf.square(mean_pz - mean_qz) / tf.exp(log_var_pz) - log_var_qz + log_var_pz, 1), 0)

    # Relative difference between the two
    delta_kl = tf.abs(kl_approx - kl) / kl

    return [delta_kl, kl_approx, kl, index]
