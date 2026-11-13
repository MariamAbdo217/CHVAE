import numpy as np
import tensorflow as tf
import Helpers
import Evaluation
from Encoder import ConditionalEncoder
from Decoder import Decoder


class CCHVAE(tf.keras.Model):
    # The whole C-CHVAE: encoder + decoder + loss + optimizer.
    # Replaces Graph.C_CHVAE_graph (training graph) and Generator.samples_generator_c (test-time graph).

    def __init__(self, types_list, types_list_c, z_dim=2, y_dim=5, s_dim=3, y_dim_partition=None,
                 learning_rate=1e-3, degree_active=0.95):
        super().__init__()
        self.types_list = types_list
        self.types_list_c = types_list_c
        self.z_dim, self.s_dim = z_dim, s_dim
        self.degree_active = degree_active

        # Size of y for every feature (default: y_dim for each feature, as in the original)
        if not y_dim_partition:
            y_dim_partition = [y_dim] * len(types_list)
        self.y_dim_partition = list(y_dim_partition)
        self.y_dim_output = int(np.sum(y_dim_partition))

        self.encoder = ConditionalEncoder(len(types_list), z_dim, s_dim)
        self.decoder = Decoder(types_list, self.y_dim_partition)
        self.optimizer = tf.keras.optimizers.Adam(learning_rate)

    def _normalize(self, batch, batch_c):
        # Normalize with the statistics of THIS batch (as in the original, also at test time)
        X_list, norm_params, _ = Helpers.batch_normalization(batch, self.types_list)
        # Conditioning features use their own types (the original used self.types_list here)
        X_list_c, _, _ = Helpers.batch_normalization(batch_c, self.types_list_c)
        return X_list, norm_params, tf.concat(X_list_c, 1)

    def _elbo(self, batch, batch_c, tau):
        # Training-time forward pass with random s and z; returns ELBO and its parts
        X_list, norm_params, X_c = self._normalize(batch, batch_c)
        X = tf.concat(X_list, 1)

        # Encoder: s with Gumbel-softmax, z with the reparameterization trick
        s, log_pi = self.encoder.q_s(X, X_c, tau, sample=True)
        z, q_z = self.encoder.q_z(X_list, X_c, s, sample=True)
        p_z = self.encoder.p_z(s)

        # Decoder and log-probabilities of the real (not normalized) data
        theta = self.decoder(z)
        log_p_x, _, _ = Evaluation.loglik_evaluation(batch, self.types_list, theta, norm_params)

        return Evaluation.cost_function(log_p_x, {'z': p_z}, {'s': log_pi, 'z': q_z},
                                        self.types_list, self.z_dim, self.y_dim_output, self.s_dim)

    @tf.function
    def train_step(self, batch, batch_c, tau):
        # One Adam step that minimizes -ELBO on one mini-batch
        with tf.GradientTape() as tape:
            ELBO, loss_rec, KL_z, KL_s = self._elbo(batch, batch_c, tau)
            loss = -ELBO
        grads = tape.gradient(loss, self.trainable_variables)
        self.optimizer.apply_gradients(zip(grads, self.trainable_variables))
        return loss, tf.reduce_mean(loss_rec), tf.reduce_mean(KL_z), tf.reduce_mean(KL_s)

    def test_time(self, batch, batch_c):
        # Deterministic encoder (argmax for s, mean for z) -> decoder -> loglik samples
        batch = [tf.convert_to_tensor(b, tf.float32) for b in batch]
        batch_c = [tf.convert_to_tensor(b, tf.float32) for b in batch_c]
        X_list, norm_params, X_c = self._normalize(batch, batch_c)
        X = tf.concat(X_list, 1)

        s, log_pi = self.encoder.q_s(X, X_c, tau=1.0, sample=False)
        z, q_z = self.encoder.q_z(X_list, X_c, s, sample=False)
        p_z = self.encoder.p_z(s)
        theta = self.decoder(z)
        log_p_x, samples_x, params_x = Evaluation.loglik_evaluation(batch, self.types_list, theta, norm_params)

        # Which latent dimensions are "active" (only used when degree_active != 1 in the search)
        delta_kl = Evaluation.kl_z_diff({'z': p_z}, {'s': log_pi, 'z': q_z}, self.degree_active, self.z_dim)

        return {'s': s.numpy(), 'z': z.numpy(), 'theta': theta,
                'samples_x': [x.numpy() for x in samples_x], 'log_p_x': log_p_x, 'params_x': params_x,
                'normalization_params': norm_params, 'delta_kl': delta_kl}

    def perturbed_decoder(self, z_tilde):
        # Decoder only: a given (perturbed) z -> theta, used by the counterfactual search
        return self.decoder(tf.convert_to_tensor(z_tilde, tf.float32))

    def call(self, inputs):
        # Keras needs call(); here it is the test-time decoder output for (batch, batch_c)
        batch, batch_c = inputs
        return self.test_time(batch, batch_c)['theta']

    def n_trainable_params(self):
        # Total number of trainable numbers (weights + biases)
        return int(sum(np.prod(v.shape) for v in self.trainable_variables))
