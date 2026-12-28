"""One-shot identity-aware mixed negatives. This module never fits a model."""
import numpy as np
from scipy.special import expit


def frozen_score(features, parameters):
    x = np.asarray(features, dtype=float)
    mean = np.asarray(parameters["scaler_mean"], dtype=float)
    scale = np.asarray(parameters["scaler_scale"], dtype=float)
    coef = np.asarray(parameters["class1_coef"], dtype=float)
    intercept = float(parameters["class1_intercept"])
    if x.ndim != 2 or x.shape[1] != 7 or any(a.shape != (7,) for a in [mean, scale, coef]):
        raise ValueError("Expected seven features and seven-dimensional parameters")
    if not all(np.isfinite(a).all() for a in [x, mean, scale, coef]) or not np.isfinite(intercept):
        raise ValueError("Nonfinite selector input")
    if np.any(scale <= 0):
        raise ValueError("Nonpositive scaler")
    return expit(((x - mean) / scale) @ coef + intercept)


def replay(labels, seed, per_class=2500):
    y = np.asarray(labels)
    rng = np.random.default_rng(seed + 19)
    samples = []
    for label in [0, 1]:
        pool = np.flatnonzero(y == label)
        if not len(pool):
            raise ValueError("Empty class")
        samples.append(rng.choice(pool, per_class, replace=len(pool) < per_class))
    permutation = rng.permutation(2 * per_class)
    return samples[0], samples[1], permutation


def mixed_indices(labels, identity_codes, identities, features, selectors, seed):
    y = np.asarray(labels)
    codes = np.asarray(identity_codes)
    x = np.asarray(features)
    if len(y) != len(codes) or len(y) != len(x):
        raise ValueError("Inconsistent slot arrays")
    if codes.dtype.kind not in "iu" or codes.min() < 0 or codes.max() >= len(identities):
        raise ValueError("Invalid identity codes")
    if len(set(identities)) != len(identities) or len(selectors) != 3:
        raise ValueError("Ambiguous identities or selector count")
    unique, first, inverse = np.unique(codes, return_index=True, return_inverse=True)
    # Every repeated identity must have exactly the same features and label.
    if not np.array_equal(y, y[first[inverse]]) or not np.array_equal(x, x[first[inverse]]):
        raise ValueError("Repeated identity has inconsistent features or labels")
    negative = np.flatnonzero(y == 0)
    neg_codes, first_negative = np.unique(codes[negative], return_index=True)
    representatives = negative[first_negative]
    scores = np.mean([frozen_score(x[representatives], p) for p in selectors], axis=0)
    if not np.isfinite(scores).all():
        raise ValueError("Nonfinite selector score")
    order = sorted(range(len(neg_codes)), key=lambda i: (-scores[i], identities[neg_codes[i]]))
    pool_count = int(np.ceil(0.10 * len(neg_codes)))
    if pool_count < 1250:
        raise ValueError("Hard pool has fewer than 1250 identities")
    hard_pool = np.asarray(order[:pool_count])
    selected = np.random.default_rng(seed + 2026112601).choice(hard_pool, 1250, replace=False)
    hard = representatives[selected]
    random_pool = negative[~np.isin(codes[negative], codes[hard])]
    if len(random_pool) < 1250:
        raise ValueError("Random pool has fewer than 1250 slots")
    random = np.random.default_rng(seed + 2026112602).choice(random_pool, 1250, replace=False)
    old_negative, positive, permutation = replay(y, seed)
    baseline = np.concatenate([old_negative, positive])[permutation]
    improved = np.concatenate([hard, random, positive])[permutation]
    score_by_code = dict(zip(neg_codes.tolist(), scores.tolist()))
    pool_codes = set(neg_codes[hard_pool].tolist())
    return dict(baseline=baseline, improved=improved, positive=positive, permutation=permutation,
                hard=hard, random=random, negative_scores=score_by_code,
                hard_pool_codes=pool_codes, unique_negatives=len(neg_codes), hard_pool_size=pool_count)
