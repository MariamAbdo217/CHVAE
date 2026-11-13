# =====================================================================================
# Loglik.py: the PROBABILITY FORMULAS, one per feature type
# -------------------------------------------------------------------------------------
# What it does:
#   The decoder gives "theta" (the settings of a probability formula) for each feature.
#   This file uses theta in two ways:
#
#   loglik_<type>       (TensorFlow, used in TRAINING)
#       - log_p_x : how likely the REAL value is under theta (a score: higher = better
#                   rebuilt). Training tries to make this as high as possible.
#       - samples : one random value drawn from theta.
#
#   loglik_test_<type>  (numpy, used in the SEARCH)
#       - samples : one random value drawn from theta. This is the actual number that
#                   appears in a counterfactual (e.g. income = 2,538).
#
#   Formula per type:
#     pos   (credit-card use, debt ratio, income): log-normal, i.e. log(1 + x) is
#           bell-shaped. Sample = exp(random bell-curve value) - 1.
#     count (late payments, open lines, real-estate loans): Poisson (whole numbers).
#     real, cat, ordinal: not used by GMSC.
#
# Its role in the project:
#   Evaluation.py calls these functions; CCHVAE.py (training) and Sampling.py (search)
#   go through Evaluation.py.
# =====================================================================================
import tensorflow as tf
import tensorflow_probability as tfp
import numpy as np
import Helpers
from scipy.special import softmax
from scipy.special import expit

# Short name for the distributions library, so we type less
tfd = tfp.distributions


def loglik_real(batch_data, list_type, theta, normalization_params):
    # Real-valued feature: modeled as a Normal (bell curve) distribution
    output = dict()
    epsilon = tf.constant(1e-6, dtype=tf.float32)   # tiny number to avoid dividing by zero

    data = batch_data

    # Mean and variance of the real data (computed earlier in batch_normalization)
    data_mean, data_var = normalization_params
    data_var = tf.clip_by_value(data_var, epsilon, np.inf)   # variance can't be below epsilon

    # What the decoder predicts: a mean and a raw (unconstrained) variance
    est_mean, est_var = theta
    # softplus makes the variance positive; clip keeps it between epsilon and 1
    est_var = tf.clip_by_value(tf.nn.softplus(est_var), epsilon, 1.0)

    # Move the prediction from "normalized scale" back to the original data scale
    est_mean = tf.sqrt(data_var) * est_mean + data_mean
    est_var = data_var * est_var

    # Log of the Normal probability of the data (this is the Normal formula, summed over features)
    log_p_x = -0.5 * tf.reduce_sum(tf.math.squared_difference(data, est_mean) / est_var, 1) \
              - int(list_type['dim']) * 0.5 * tf.math.log(2 * np.pi) \
              - 0.5 * tf.reduce_sum(tf.math.log(est_var), 1)

    output['log_p_x'] = log_p_x
    output['params'] = [est_mean, est_var]
    # Draw one random value from the predicted Normal distribution
    output['samples'] = tfd.Normal(est_mean, tf.sqrt(est_var)).sample()

    return output


def loglik_pos(batch_data, list_type, theta, normalization_params):
    # Positive feature: modeled as a Log-normal (the log of the data is Normal)
    output = dict()
    epsilon = tf.constant(1e-6, dtype=tf.float32)

    data_mean_log, data_var_log = normalization_params
    data_var_log = tf.clip_by_value(data_var_log, epsilon, np.inf)

    data = batch_data
    data_log = tf.math.log(1.0 + data)   # the +1 lets zeros work

    est_mean, est_var = theta
    est_var = tf.clip_by_value(tf.nn.softplus(est_var), epsilon, 1.0)

    est_mean = tf.sqrt(data_var_log) * est_mean + data_mean_log
    est_var = data_var_log * est_var

    log_p_x = -0.5 * tf.reduce_sum(tf.math.squared_difference(data_log, est_mean) / est_var, 1) \
              - 0.5 * tf.reduce_sum(tf.math.log(2 * np.pi * est_var), 1) \
              - tf.reduce_sum(data_log, 1)

    output['log_p_x'] = log_p_x
    output['params'] = [est_mean, est_var]
    # Sample in log space, then undo the log(1 + x)
    output['samples'] = tf.exp(tfd.Normal(est_mean, tf.sqrt(est_var)).sample()) - 1.0

    return output


def loglik_cat(batch_data, list_type, theta, normalization_params):
    # Categorical feature (one-hot): modeled with softmax probabilities
    output = dict()

    data = batch_data
    log_pi = theta   # the decoder's raw scores, one per category

    # Minus the cross-entropy = log probability of the true category
    log_p_x = -tf.nn.softmax_cross_entropy_with_logits(logits=log_pi, labels=data)

    output['log_p_x'] = log_p_x
    output['params'] = log_pi
    # Pick a random category using the softmax probabilities, as one-hot
    output['samples'] = tf.one_hot(tfd.Categorical(probs=tf.nn.softmax(log_pi)).sample(),
                                   depth=int(list_type['dim']))

    return output


def loglik_ordinal(batch_data, list_type, theta, normalization_params):
    # Ordinal feature (ordered categories, like low < medium < high)
    output = dict()
    epsilon = tf.constant(1e-6, dtype=tf.float32)

    data = batch_data
    batch_size = tf.shape(data)[0]

    partition_param, mean_param = theta
    mean_value = tf.reshape(mean_param, [-1, 1])
    # cumsum of positive numbers = thresholds that always increase
    theta_values = tf.cumsum(tf.clip_by_value(tf.nn.softplus(partition_param), epsilon, 1e20), 1)
    sigmoid_est_mean = tf.nn.sigmoid(theta_values - mean_value)
    # Probability of each category = difference between neighbouring sigmoids
    mean_probs = tf.concat([sigmoid_est_mean, tf.ones([batch_size, 1], tf.float32)], 1) \
                 - tf.concat([tf.zeros([batch_size, 1], tf.float32), sigmoid_est_mean], 1)

    # Turn the thermometer-encoded data into a one-hot of the true category
    true_values = tf.one_hot(tf.reduce_sum(tf.cast(data, tf.int32), 1) - 1, int(list_type['dim']))

    log_p_x = tf.math.log(tf.clip_by_value(tf.reduce_sum(mean_probs * true_values, 1), epsilon, 1e20))

    output['log_p_x'] = log_p_x
    output['params'] = mean_probs
    output['samples'] = tf.sequence_mask(
        1 + tfd.Categorical(logits=tf.math.log(tf.clip_by_value(mean_probs, epsilon, 1e20))).sample(),
        int(list_type['dim']), dtype=tf.float32)

    return output


def loglik_count(batch_data, list_type, theta, normalization_params):
    # Count feature (0, 1, 2, ...): modeled as a Poisson distribution
    output = dict()
    epsilon = tf.constant(1e-6, dtype=tf.float32)

    data = batch_data

    # Poisson rate must be positive, so softplus + clip
    est_lambda = tf.clip_by_value(tf.nn.softplus(theta), epsilon, 1e20)

    log_p_x = -tf.reduce_sum(
        tf.nn.log_poisson_loss(targets=data, log_input=tf.math.log(est_lambda), compute_full_loss=True), 1)

    output['log_p_x'] = log_p_x
    output['params'] = est_lambda
    output['samples'] = tfd.Poisson(rate=est_lambda).sample()

    return output

def loglik_test_real(theta, normalization_params, list_type):

    output = dict()
    epsilon = 1e-6

    # Data outputs
    data_mean, data_var = normalization_params
    data_var = np.clip(data_var, epsilon, np.inf)

    # Estimated parameters
    est_mean, est_var = theta
    soft_plus_est_var = np.log(1 + np.exp(-np.abs(est_var))) + np.maximum(est_var, 0)
    est_var = np.clip(soft_plus_est_var, epsilon, 1.0)  # Must be positive

    # Affine transformation of the parameters
    est_mean = np.sqrt(data_var) * est_mean + data_mean
    est_var = data_var * est_var

    # Outputs
    output['samples'] = np.random.normal(est_mean, np.sqrt(est_var))
    output['params'] = [est_mean, est_var]

    return output


def loglik_test_pos(theta, normalization_params, list_type):

    # Log-normal distribution
    output = dict()
    epsilon = 1e-6

    # Data outputs
    data_mean_log, data_var_log = normalization_params
    data_var_log = np.clip(data_var_log, epsilon, np.inf)

    est_mean, est_var = theta
    soft_plus_est_var = np.log(1 + np.exp(-np.abs(est_var))) + np.maximum(est_var, 0)
    est_var = np.clip(soft_plus_est_var, epsilon, 1.0)

    # Affine transformation of the parameters
    est_mean = np.sqrt(data_var_log) * est_mean + data_mean_log
    est_var = data_var_log * est_var

    output['samples'] = np.exp(np.random.normal(est_mean, np.sqrt(est_var))) - 1.0
    output['params'] = [est_mean, est_var]

    return output


def loglik_test_cat(theta, normalization_params, list_type):
    output = dict()

    # Data outputs
    log_pi = theta

    est_cat = Helpers.cat_sample(log_pi)
    estimated_samples = Helpers.indices_to_one_hot(est_cat, int(list_type['dim']))

    output['samples'] = estimated_samples
    output['params'] = log_pi

    return output


def loglik_test_ordinal(theta, normalization_params, list_type):
    output = dict()
    epsilon = 1e-6

    # We need to force that the outputs of the network increase with the categories
    partition_param, mean_param = theta

    batch_size = mean_param.shape[0]

    mean_value = mean_param.reshape(-1, 1)
    soft_plus_partition_param = np.log(1 + np.exp(-np.abs(partition_param))) + np.maximum(partition_param, 0)

    theta_values = np.cumsum(np.clip(soft_plus_partition_param, epsilon, 1e20), axis=1)
    sigmoid_est_mean = expit(theta_values - mean_value)
    mean_probs = np.c_[sigmoid_est_mean, np.ones(batch_size)] - np.c_[np.zeros(batch_size), sigmoid_est_mean]
    mean_probs = np.clip(mean_probs, epsilon, 1e20)

    mean_logits = np.log(mean_probs/(1-mean_probs))

    pseudo_cat = 1 + Helpers.cat_sample(mean_logits)

    output['samples'] = Helpers.sequence_mask(pseudo_cat, batch_size, int(list_type['dim']))
    output['params'] = mean_probs

    return output



def loglik_test_count(theta, normalization_params, list_type):
    output = dict()
    epsilon = 1e-6

    est_lambda = theta
    soft_plus_lambda = np.log(1 + np.exp(-np.abs(est_lambda))) + np.maximum(est_lambda, 0)
    est_lambda = np.clip(soft_plus_lambda, epsilon, 1e20)

    output['samples'] = np.random.poisson(est_lambda)
    output['params'] = est_lambda

    return output

