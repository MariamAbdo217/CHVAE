import time
import numpy as np
import tensorflow as tf
from tqdm import tqdm

import Helpers
import Evaluation


def print_loss(epoch, start_time, avg_loss, avg_KL_s, avg_KL_z):
    # Same printout as the original: train_loglik is the reconstruction term
    print("Epoch: [%2d]  time: %4.4f, train_loglik: %.8f, KL_z: %.8f, KL_s: %.8f, ELBO: %.8f"
          % (epoch, time.time() - start_time, avg_loss, avg_KL_z, avg_KL_s, avg_loss - avg_KL_z - avg_KL_s))


# -----------------------------------------------------------------------------------#
# Training
# -----------------------------------------------------------------------------------#

def train_cchvae(model, out, types_dict, types_dict_c, batch_size, epochs, display=1):
    # Trains the model on out['training'] and returns one dict of averages per epoch
    train_data = out['training'][1]
    train_data_c = out['training'][2]
    n_batches_train = train_data.shape[0] // batch_size   # the last incomplete batch is skipped
    history = []
    start_time = time.time()

    for epoch in tqdm(range(epochs)):
        # Gumbel-softmax temperature goes down slowly (annealing), never below 1e-3
        tau = tf.constant(np.max([1.0 - 0.001 * epoch, 1e-3]), tf.float32)

        # Shuffle the rows (free and conditioning features in the same order)
        random_perm = np.random.permutation(train_data.shape[0])
        train_data_aux = train_data[random_perm, :]
        train_data_aux_c = train_data_c[random_perm, :]

        sums = np.zeros(4)   # loss, reconstruction, KL_z, KL_s
        for i in range(n_batches_train):
            # One mini-batch, split into one array per feature
            data_list = Helpers.next_batch(train_data_aux, types_dict, batch_size, index_batch=i)
            data_list_c = Helpers.next_batch(train_data_aux_c, types_dict_c, batch_size, index_batch=i)
            data_list = [tf.constant(d, tf.float32) for d in data_list]
            data_list_c = [tf.constant(d, tf.float32) for d in data_list_c]

            loss, loss_rec, KL_z, KL_s = model.train_step(data_list, data_list_c, tau)
            sums += [float(loss), float(loss_rec), float(KL_z), float(KL_s)]

        avg = sums / n_batches_train
        history.append({'epoch': epoch, 'tau': float(tau), 'loss': avg[0], 'loglik': avg[1],
                        'KL_z': avg[2], 'KL_s': avg[3]})
        if epoch % display == 0:
            print_loss(epoch, start_time, avg[1], avg[3], avg[2])

    return history


# -----------------------------------------------------------------------------------#
# Counterfactual search
# -----------------------------------------------------------------------------------#

def counterfactual_search(model, out, types_dict, types_dict_c, clf, k, n_input, degree_active,
                          search_samples=1000, step_size=0.5, p=2, max_step=500,
                          dependency=None, dep_mode='none', dep_weight=1.0):
    # For every test point the classifier rejects (out['test_counter']), search for k counterfactuals.
    # Returns: array (n_points, k, n_input) with NaN where nothing was found, and a dict with details.
    # dep_mode: 'none'   = original C-CHVAE (closest approved candidate)
    #           'filter' = drop approved candidates whose dependency score is above dependency.threshold
    #           'rank'   = choose the approved candidate with the smallest distance + dep_weight * dep score
    if dep_mode not in ('none', 'filter', 'rank'):
        raise ValueError("dep_mode must be 'none', 'filter' or 'rank'")
    if dep_mode != 'none' and dependency is None:
        raise ValueError("dep_mode needs a DependencyScorer")
    test_data_counter = out['test_counter'][1]
    test_data_c_counter = out['test_counter'][2]
    n_test = test_data_counter.shape[0]

    # Test-time encoding of ALL test points at once (batch normalization uses this test batch)
    data_list = Helpers.next_batch(test_data_counter, types_dict, n_test, index_batch=0)
    data_list_c = Helpers.next_batch(test_data_c_counter, types_dict_c, n_test, index_batch=0)
    test_out = model.test_time(data_list, data_list_c)
    z_total_test = test_out['z']
    normalization_params_test = test_out['normalization_params']
    # Mask of "active" latent dimensions (only used when degree_active != 1)
    active_mask = test_out['delta_kl'][3].numpy()[0, :] * 1

    # Standardize the free features of the test points: used for the L1 distance
    scaled_test, scaler_test = Helpers.standardize(test_data_counter)

    counterfactuals, latent_tilde, latent = [], [], []
    found, steps_used, time_per_point = [], [], []
    n_approved, n_kept = 0, 0                      # approved candidates, and those kept after filtering

    for i in tqdm(range(n_test)):
        t_point = time.time()                      # time spent on this test point
        s = np.zeros((k, n_input))                 # room for k counterfactuals
        sz = np.zeros((k, model.z_dim))            # and their latent points
        ik = 0                                     # how many found so far
        l = 0                                      # inner radius of the search ring
        step = step_size
        h = l + step                               # outer radius of the search ring

        # The test point, repeated search_samples times
        test_data_c_replicated = np.repeat(test_data_c_counter[i, :].reshape(1, -1), search_samples, axis=0)
        replicated_scaled_test = np.repeat(scaled_test[i, :].reshape(1, -1), search_samples, axis=0)
        replicated_z = np.repeat(z_total_test[i].reshape(-1, model.z_dim), search_samples, axis=0)
        z = z_total_test[i].reshape(-1, model.z_dim)

        count = 0
        while True:
            count += 1
            if count > max_step:
                # Gave up: as in the original, everything found for this point is dropped
                s, sz = None, None
                break

            # Random directions, scaled to a random length between l and h
            delta_z = np.random.randn(search_samples, replicated_z.shape[1])
            d = np.random.rand(search_samples) * (h - l) + l
            norm_p = np.linalg.norm(delta_z, ord=p, axis=1)
            delta_z = delta_z * (d / norm_p).reshape(-1, 1)
            if degree_active != 1:
                # Only move along the active latent dimensions
                delta_z = delta_z * np.tile(active_mask, (search_samples, 1))
            z_tilde = replicated_z + delta_z

            # Decode the perturbed points and draw one sample of x for each
            theta_perturbed = model.perturbed_decoder(z_tilde)
            x_tilde, _ = Evaluation.loglik_evaluation_test(types_dict, theta_perturbed,
                                                           normalization_params_test, types_dict)
            x_tilde = np.concatenate(x_tilde, axis=1)

            # L1 distance to the test point on standardized free features
            scaled_tilde = scaler_test.transform(x_tilde)
            d_scale = np.sum(np.abs(scaled_tilde - replicated_scaled_test), axis=1)

            # Ask the classifier (input = conditioning features, then free features)
            x_free = x_tilde
            x_tilde = np.c_[test_data_c_replicated, x_tilde]
            y_tilde = clf.predict(x_tilde)
            indices_adv = np.where(y_tilde == 0)[0]
            n_approved += len(indices_adv)

            # Selection cost: distance only (original), or distance + dependency score (ranking)
            cost = d_scale
            if dep_mode != 'none' and len(indices_adv):
                dep_score = dependency.score(test_data_c_replicated, x_free)
                if dep_mode == 'filter':
                    # Hard filtering: keep only approved candidates that respect the learned graph
                    indices_adv = indices_adv[dep_score[indices_adv] <= dependency.threshold]
                else:
                    cost = d_scale + dep_weight * dep_score
            n_kept += len(indices_adv)

            if len(indices_adv) == 0:
                # No candidate in this ring: move the ring outward
                l = h
                h = l + step
            elif all(s[k - 1, :] == 0):
                # Keep the best candidate (closest, or lowest cost when ranking), then move the ring outward
                indx = indices_adv[np.argmin(cost[indices_adv])]
                assert y_tilde[indx] != 1
                s[ik, :] = x_tilde[indx, :]
                sz[ik, :] = z_tilde[indx, :]
                ik += 1
                l = h
                h = l + step
            else:
                # k counterfactuals found
                break

        # s is None when the search gave up: store NaN so the final array has one shape
        found.append(s is not None)
        steps_used.append(count)
        time_per_point.append(time.time() - t_point)
        counterfactuals.append(s if s is not None else np.full((k, n_input), np.nan))
        latent_tilde.append(sz if sz is not None else np.full((k, model.z_dim), np.nan))
        latent.append(z)

    info = {'found': np.array(found), 'steps': np.array(steps_used), 'time': np.array(time_per_point),
            'latent_tilde': np.array(latent_tilde), 'latent': np.array(latent),
            'n_approved': n_approved, 'n_kept': n_kept}
    return np.array(counterfactuals), info
