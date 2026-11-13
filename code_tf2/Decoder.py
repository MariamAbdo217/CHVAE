# =====================================================================================
# Decoder.py: the DECODER of the C-CHVAE (turns a spot on the map back into a person)
# -------------------------------------------------------------------------------------
# What it does:
#   Takes a spot z on the map (2 numbers) and gives a "description" of a person:
#   for every feature, the settings of its probability formula (called theta).
#     - pos feature (e.g. income):  a typical value and how spread out it is
#     - count feature (e.g. late payments): the expected count (Poisson rate)
#   It does NOT give exact numbers; Loglik.py turns theta into numbers.
#   Steps: z (2 numbers) -> y (5 numbers per feature) -> theta for each feature.
#
# Its role in the project:
#   CCHVAE.py creates one Decoder. It is used in training (rebuild real people),
#   at test time, and in the search (decode every dart thrown around a person's z).
# =====================================================================================
import numpy as np
import tensorflow as tf
from Encoder import make_dense


class Decoder(tf.keras.layers.Layer):
    # Holds every layer of the decoder: z -> y -> theta (one theta per feature).
    # Layers are created once, so training, test time and the counterfactual search share weights.

    def __init__(self, types_list, y_dim_partition):
        super().__init__()
        self.types_list = types_list
        # How many y units each feature gets, e.g. [5, 5, ..., 5]
        self.y_dim_partition = [int(v) for v in y_dim_partition]
        if len(self.y_dim_partition) != len(types_list):
            raise ValueError("y_dim_partition needs one entry per feature")
        # Start/end index of each feature's piece of y
        self.cuts = np.insert(np.cumsum(self.y_dim_partition), 0, 0)

        # z -> y: one linear layer (no activation, as in the original)
        self.y_layer = make_dense(int(np.sum(self.y_dim_partition)), 'layer_h1_')

        # y_i -> theta_i: small layers per feature, depending on its type
        self.theta_layers = []
        for i, t in enumerate(types_list):
            dim = int(t['dim'])
            if t['type'] in ('real', 'pos'):
                # a mean layer and a (raw) variance layer
                layers = [make_dense(dim, f'layer_h2{i}'), make_dense(dim, f'layer_h2_sigma{i}')]
            elif t['type'] == 'count':
                # one layer for the Poisson rate
                layers = [make_dense(dim, f'layer_h2{i}')]
            elif t['type'] == 'cat':
                # dim - 1 scores; the first category's score is fixed to 0
                layers = [make_dense(dim - 1, f'layer_h2{i}')]
            elif t['type'] == 'ordinal':
                # dim - 1 thresholds and one mean
                layers = [make_dense(dim - 1, f'layer_h2{i}'), make_dense(1, f'layer_h2_sigma{i}')]
            else:
                raise ValueError(f"unknown type {t['type']}")
            self.theta_layers.append(layers)

    def call(self, z):
        # Returns theta: a list with one entry per feature
        y = self.y_layer(z)
        theta = []
        for i, t in enumerate(self.types_list):
            # This feature's piece of y
            y_i = y[:, self.cuts[i]:self.cuts[i + 1]]
            layers = self.theta_layers[i]
            if t['type'] in ('real', 'pos', 'ordinal'):
                theta.append([layers[0](y_i), layers[1](y_i)])
            elif t['type'] == 'count':
                theta.append(layers[0](y_i))
            elif t['type'] == 'cat':
                # put a 0 in front of the scores (avoids two equivalent solutions)
                partial = layers[0](y_i)
                theta.append(tf.concat([tf.zeros([tf.shape(y_i)[0], 1]), partial], 1))
        return theta
