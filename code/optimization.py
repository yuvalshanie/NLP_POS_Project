import numpy as np
import pickle
from typing import Any, Tuple
from preprocessing import represent_input_with_features, FeatureStatistics, Feature2id
from scipy.optimize import fmin_l_bfgs_b


def calc_objective_per_iter(w_i: np.ndarray, *args: Any) -> Tuple[float, np.ndarray]:
    """
    Negative L2-regularized conditional log-likelihood of the MEMM and its gradient.

    @param w_i: weights vector in iteration i
    @param args: (histories, represent_fn, feature2id, lam)
    @return: the negated objective and negated gradient (we minimize)
    """
    _histories, _represent_fn, feature2id, lam = args
    tags = feature2id.feature_statistics.tags

    # Linear (empirical) term: sum of weights active for the gold tags.
    linear_term = (feature2id.small_matrix @ w_i).sum()

    # Per-history normalization over all candidate tags.
    helper = np.exp(feature2id.big_matrix @ w_i).reshape(-1, len(tags))
    row_sums = helper.sum(axis=1)
    normalization_term = np.log(row_sums).sum()
    regularization = 0.5 * lam * (w_i @ w_i)

    empirical_counts = np.asarray(feature2id.small_matrix.sum(axis=0)).ravel()

    # Expected counts: probability mass each candidate tag receives, projected
    # back onto the features that fire for it.
    probs = (helper / row_sums.reshape(-1, 1)).reshape(-1)
    expected_counts = np.asarray(feature2id.big_matrix.T.multiply(probs).T.sum(axis=0)).ravel()

    likelihood = linear_term - normalization_term - regularization
    grad = empirical_counts - expected_counts - lam * w_i

    return -likelihood, -grad


def _strip_training_data(feature2id: Feature2id) -> None:
    """
    Drop everything that is only needed during training so the pickled model
    stays small. Inference still needs feature_to_idx, the tag set and the
    per-word tag dictionary, so those are kept.
    """
    feature2id.small_matrix = None
    feature2id.big_matrix = None
    feature2id.histories_features = None
    stats = feature2id.feature_statistics
    stats.histories = []
    stats.feature_rep_dict = {}


def get_optimal_vector(statistics: FeatureStatistics, feature2id: Feature2id, lam: float,
                       weights_path: str, maxiter: int = 400) -> None:
    """
    Optimize the MEMM weights with L-BFGS-B and pickle (optimal_params, feature2id).

    Weights are initialized from a fixed RNG so reruns are reproducible. Before
    saving we strip the large training matrices from feature2id.
    """
    args = (statistics.histories, represent_input_with_features, feature2id, lam)

    rng = np.random.default_rng(0)
    w_0 = rng.normal(0, 0.01, feature2id.n_total_features)

    optimal_params = fmin_l_bfgs_b(func=calc_objective_per_iter,
                                   x0=w_0,
                                   args=args,
                                   maxiter=maxiter,
                                   epsilon=1e-7,
                                   bounds=None)

    _strip_training_data(feature2id)
    with open(weights_path, 'wb+') as f:
        pickle.dump((optimal_params, feature2id), f)
