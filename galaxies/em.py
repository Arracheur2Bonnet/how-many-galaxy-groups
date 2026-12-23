"""Gaussian mixture fitted by Expectation-Maximization, written with NumPy only.

scikit-learn is used in the tests to check this implementation, never inside it.
"""
import numpy as np


def logsumexp(a, axis):
    # subtract the maximum before exponentiating, so that exp never overflows or underflows to 0
    m = a.max(axis=axis, keepdims=True)
    return (m + np.log(np.exp(a - m).sum(axis=axis, keepdims=True))).squeeze(axis)


def log_gaussian(X, means, covs):
    """log N(x_i | mu_k, Sigma_k) for every point i and component k, shape (n, K)."""
    d = X.shape[1]
    L = np.linalg.cholesky(covs)                      # (K, d, d)
    L_inv = np.linalg.inv(L)
    diff = X[:, None, :] - means[None, :, :]          # (n, K, d)
    z = np.einsum("kij,nkj->nki", L_inv, diff)        # whitened residuals
    log_det = 2 * np.log(np.diagonal(L, axis1=1, axis2=2)).sum(axis=1)
    return -0.5 * ((z ** 2).sum(axis=2) + log_det + d * np.log(2 * np.pi))


def e_step(X, weights, means, covs):
    """Responsibilities r_ik = p(z_i = k | x_i) and the observed log-likelihood."""
    log_joint = np.log(weights) + log_gaussian(X, means, covs)
    # Bayes rule in log space, same trick as logsumexp
    m = log_joint.max(axis=1, keepdims=True)
    joint = np.exp(log_joint - m)
    total = joint.sum(axis=1, keepdims=True)
    return joint / total, float((m + np.log(total)).sum())


def m_step(X, resp, floor):
    n, d = X.shape
    nk = resp.sum(axis=0)
    weights = nk / n
    means = resp.T @ X / nk[:, None]
    diff = X[:, None, :] - means[None, :, :]
    covs = np.einsum("nk,nki,nkj->kij", resp, diff, diff) / nk[:, None, None]
    # floor on the eigenvalues of each covariance: keeps a component from collapsing onto one point,
    # where the likelihood would go to +infinity. Raising only the eigenvalues below the floor gives the
    # maximum-likelihood covariance under the constraint "eigenvalues >= floor", so EM stays monotone
    # (adding the floor to every eigenvalue, a ridge, would not).
    eigval, eigvec = np.linalg.eigh(covs)
    covs = (eigvec * np.maximum(eigval, floor)[:, None, :]) @ np.transpose(eigvec, (0, 2, 1))
    return weights, means, covs


def kmeanspp_start(X, K, rng, floor):
    """k-means++ seeds, then one M-step on the hard assignment (the lecture's usual default start)."""
    n = len(X)
    centres = [X[rng.integers(n)]]
    d2 = ((X - centres[0]) ** 2).sum(axis=1)
    for _ in range(1, K):
        # a new centre far from the existing ones is more likely
        centres.append(X[rng.choice(n, p=d2 / d2.sum())])
        d2 = np.minimum(d2, ((X - centres[-1]) ** 2).sum(axis=1))
    labels = ((X[:, None, :] - np.array(centres)[None]) ** 2).sum(axis=2).argmin(axis=1)
    # a tiny share for every component, so a tied centre never gets an empty cluster
    resp = np.eye(K)[labels] * (1 - 1e-6) + 1e-6 / K
    return m_step(X, resp, floor)


def random_start(X, K, rng, floor):
    # K distinct data points as centres, the overall covariance for every component:
    # a cheap, non-symmetric start (equal centres would already be a fixed point)
    means = X[rng.choice(len(X), K, replace=False)]
    covs = np.repeat(np.atleast_2d(np.cov(X.T))[None], K, axis=0)
    return np.full(K, 1 / K), means, covs


def split_start(previous, spread=0.5, k=None):
    """Warm start for K components from the best fit with K-1 (the lecture's 'previous fit' start):
    component k (the widest one by default) is replaced by two copies with half its weight, their means moved by
    +/- spread standard deviations along its main axis. With a small spread the start has almost the
    log-likelihood of the K-1 fit, and EM, being monotone, can only increase it."""
    weights, means, covs = previous["weights"], previous["means"], previous["covs"]
    eigval, eigvec = np.linalg.eigh(covs)
    if k is None:
        k = np.argmax(weights * np.sqrt(eigval[:, -1]))
    offset = spread * np.sqrt(eigval[k, -1]) * eigvec[k, :, -1]
    return (np.concatenate([np.delete(weights, k), [weights[k] / 2] * 2]),
            np.vstack([np.delete(means, k, axis=0), means[k] - offset, means[k] + offset]),
            np.concatenate([np.delete(covs, k, axis=0), covs[[k, k]]]))


def drop_start(following, k):
    """Start for K components from a fit with K+1: component k is removed, the others share its weight."""
    weights = np.delete(following["weights"], k)
    return weights / weights.sum(), np.delete(following["means"], k, axis=0), np.delete(following["covs"], k, axis=0)


def run_em(X, weights, means, covs, floor, max_iter=1000, tol=1e-7):
    history = []
    for _ in range(max_iter):
        resp, loglik = e_step(X, weights, means, covs)
        history.append(loglik)
        # stop when the log-likelihood gains less than tol per point
        # (scikit-learn's default is 1e-3, much looser)
        if len(history) > 1 and history[-1] - history[-2] < tol * len(X):
            break
        weights, means, covs = m_step(X, resp, floor)
    # if max_iter is reached, loglik is that of the parameters before the last M-step: since EM is monotone,
    # it is a lower bound for the returned model (kept so that the saved results stay reproducible)
    return {"weights": weights, "means": means, "covs": covs, "loglik": history[-1], "history": history}


def fit_gmm(X, K, n_init=20, seed=0, floor_scale=1e-6, max_iter=1000, init="kmeans++", warm=None):
    """Best of n_init EM runs (EM only finds a local maximum), plus two starts from `warm` if given:
    a split (well separated copies) and a duplication (almost identical copies).

    floor_scale sets the eigenvalue floor relative to the mean variance of the data, so the guard does
    not depend on the unit (km/s or redshift).
    """
    X = np.asarray(X, dtype=float)
    if X.ndim == 1:
        X = X[:, None]
    floor = floor_scale * np.trace(np.atleast_2d(np.cov(X.T))) / X.shape[1]
    rng = np.random.default_rng(seed)
    start = kmeanspp_start if init == "kmeans++" else random_start
    starts = [start(X, K, rng, floor) for _ in range(n_init)]
    if warm is not None:
        starts += [split_start(warm, 0.5), split_start(warm, 0.05)]
    runs = [run_em(X, *s, floor, max_iter) for s in starts]
    best = max(runs, key=lambda r: r["loglik"])
    best["all_logliks"] = np.array([r["loglik"] for r in runs])
    return best


def fit_path(X, ks, **kwargs):
    """Fits for K = 1, 2, ..., each K also started from the best K-1 fit (see fit_gmm)."""
    fits, previous = {}, None
    for K in ks:
        previous = fit_gmm(X, K, warm=previous if previous is not None and len(previous["weights"]) == K - 1 else None,
                           **kwargs)
        fits[K] = previous
    return fits


def n_parameters(K, d):
    # K-1 free weights, K means of size d, K full covariances with d(d+1)/2 numbers each
    return (K - 1) + K * d + K * d * (d + 1) // 2


def criteria(loglik, K, d, n):
    """AIC, AICc and BIC in the 'minimise' convention of scikit-learn."""
    m = n_parameters(K, d)
    aic = -2 * loglik + 2 * m
    return {
        "aic": aic,
        "aicc": aic + 2 * m * (m + 1) / (n - m - 1),
        "bic": -2 * loglik + m * np.log(n),
    }


def mixture_logpdf(X, model):
    """log-density of new points under a fitted mixture (used for held-out scoring)."""
    X = np.asarray(X, dtype=float)
    if X.ndim == 1:
        X = X[:, None]
    return logsumexp(np.log(model["weights"]) + log_gaussian(X, model["means"], model["covs"]), axis=1)


def predict_proba(X, model):
    X = np.asarray(X, dtype=float)
    if X.ndim == 1:
        X = X[:, None]
    return e_step(X, model["weights"], model["means"], model["covs"])[0]
