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

def select_k(cost, scaled, k, select, div_weight=1.0, effort_w=None):
    # Picks k different candidates from a pool. cost: (n,), scaled: (n, features) standardized values.
    # 'topk'   : the k cheapest (exact duplicates skipped).
    # 'diverse': greedy max-min. First the cheapest; then repeatedly the candidate minimizing
    #            cost - div_weight * min_{chosen} ||candidate - chosen||_1   (standardized units,
    #            weighted by effort if given), skipping exact duplicates.
    w = np.ones(scaled.shape[1]) if effort_w is None else effort_w
    order = np.argsort(cost)
    chosen = []
    if select == 'topk':
        for j in order:
            if all(np.abs(scaled[j] - scaled[c]) @ w > 1e-6 for c in chosen):
                chosen.append(int(j))
            if len(chosen) == k:
                break
        return chosen
    chosen = [int(order[0])]
    dmin = np.abs(scaled - scaled[order[0]]) @ w
    while len(chosen) < k:
        obj = cost - div_weight * dmin
        obj[dmin <= 1e-6] = np.inf               # duplicates (and the chosen ones) are not allowed
        j = int(np.argmin(obj))
        if not np.isfinite(obj[j]):
            break
        chosen.append(j)
        dmin = np.minimum(dmin, np.abs(scaled - scaled[j]) @ w)
    return chosen


def counterfactual_search(model, out, types_dict, types_dict_c, clf, k, n_input, degree_active,
                          search_samples=1000, step_size=0.5, p=2, max_step=500,
                          dependency=None, dep_mode='none', dep_weight=1.0,
                          action=None, select='closest', div_weight=1.0):
    # For every test point the classifier rejects (out['test_counter']), search for k counterfactuals.
    # Returns: array (n_points, k, n_input) with NaN where nothing was found, and a dict with details.
    # dep_mode: 'none'   = original C-CHVAE (closest approved candidate)
    #           'filter' = drop approved candidates whose dependency score is above dependency.threshold
    #           'rank'   = choose the approved candidate with the smallest distance + dep_weight * dep score
    # action:   None, or a dict for ACTIONABILITY (final delivery):
    #             'no_decrease': bool array over the free features that can never go down (e.g. past late payments)
    #             'weights':     effort weight per free feature; the distance becomes sum_j weight_j * |change_j| / sd_j
    #           a candidate's 'no_decrease' features are raised back to at least the person's real values
    #           (repair), then the classifier and the dependency model judge the repaired candidate.
    # select:   'closest' = one counterfactual per ring (original behaviour)
    #           'topk'    = the k lowest-cost candidates (pool collected over rings until k are found)
    #           'diverse' = k candidates chosen greedily: lowest cost first, then each next one minimizes
    #                       cost - div_weight * (distance to the nearest one already chosen)   (DIVERSITY)
    if dep_mode not in ('none', 'filter', 'rank'):
        raise ValueError("dep_mode must be 'none', 'filter' or 'rank'")
    if dep_mode != 'none' and dependency is None:
        raise ValueError("dep_mode needs a DependencyScorer")
    if select not in ('closest', 'topk', 'diverse'):
        raise ValueError("select must be 'closest', 'topk' or 'diverse'")
    effort_w = None if action is None else np.asarray(action['weights'], dtype=float)
    no_dec = None if action is None else np.asarray(action['no_decrease'], dtype=bool)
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
        empty = 0                                  # rings in a row without a usable candidate
        h = l + step                               # outer radius of the search ring

        # The test point, repeated search_samples times
        test_data_c_replicated = np.repeat(test_data_c_counter[i, :].reshape(1, -1), search_samples, axis=0)
        replicated_scaled_test = np.repeat(scaled_test[i, :].reshape(1, -1), search_samples, axis=0)
        replicated_z = np.repeat(z_total_test[i].reshape(-1, model.z_dim), search_samples, axis=0)
        z = z_total_test[i].reshape(-1, model.z_dim)

        count = 0
        pool_x, pool_cost, pool_scaled = [], [], []   # candidate pool for 'topk' / 'diverse'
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
            # Far from the person, a decoded value can overflow (exp of a huge number). Such a candidate is
            # replaced by the person's own values, so the classifier rejects it and it is never chosen.
            bad = ~np.all(np.isfinite(x_tilde) & (np.abs(x_tilde) < 1e12), axis=1)
            x_tilde[bad] = test_data_counter[i]
            if no_dec is not None:
                # Actionability: history that cannot be undone (past late payments, ...) is put back to at least
                # the person's real value BEFORE the classifier and the dependency model see the candidate
                x_tilde[:, no_dec] = np.maximum(x_tilde[:, no_dec], test_data_counter[i, no_dec])

            # L1 distance to the test point on standardized free features
            scaled_tilde = scaler_test.transform(x_tilde)
            abs_scaled = np.abs(scaled_tilde - replicated_scaled_test)
            d_scale = np.sum(abs_scaled, axis=1) if effort_w is None else abs_scaled @ effort_w

            # Ask the classifier (input = conditioning features, then free features)
            x_free = x_tilde
            x_tilde = np.c_[test_data_c_replicated, x_tilde]
            y_tilde = clf.predict(x_tilde)
            indices_adv = np.where(y_tilde == 0)[0]
            n_approved += len(indices_adv)

            # Selection cost: distance only (original), or distance + dependency score (ranking)
            cost = d_scale
            if dep_mode != 'none' and len(indices_adv):
                # score only the approved candidates (the others are never chosen): same result, faster
                dep_score = np.zeros(len(x_free))
                dep_score[indices_adv] = dependency.score(test_data_c_replicated[indices_adv], x_free[indices_adv])
                if dep_mode == 'filter':
                    # Hard filtering: keep only approved candidates that respect the learned graph
                    indices_adv = indices_adv[dep_score[indices_adv] <= dependency.threshold]
                else:
                    cost = d_scale + dep_weight * dep_score
            n_kept += len(indices_adv)
            if select != 'closest':
                # Collect the usable candidates; stop as soon as the pool holds k different ones
                if len(indices_adv):
                    pool_x.append(x_tilde[indices_adv])
                    pool_cost.append(cost[indices_adv])
                    pool_scaled.append(scaled_tilde[indices_adv])
                if sum(len(c) for c in pool_cost) >= k:
                    P, C, S = np.concatenate(pool_x), np.concatenate(pool_cost), np.concatenate(pool_scaled)
                    pick = select_k(C, S, k, select, div_weight, effort_w)
                    if len(pick) == k:
                        s, sz = P[pick], np.full((k, model.z_dim), np.nan)
                        break
                if not len(indices_adv):
                    empty += 1
                    if empty % 10 == 0:
                        step = min(2 * step, 4.0)      # 10 empty rings in a row: widen the rings (at most 4)
                l = h                                  # not enough different candidates yet: next ring
                h = l + step
                continue

            if len(indices_adv) == 0:
                # No candidate in this ring: move the ring outward (10 empty rings in a row: double the width)
                empty += 1
                if empty % 10 == 0:
                    step = min(2 * step, 4.0)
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
