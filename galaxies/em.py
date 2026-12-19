"""Gaussian mixture fitted by Expectation-Maximization, written with NumPy only.

scikit-learn is used in the tests to check this implementation, never inside it.
"""
import numpy as np
from scipy.special import logsumexp


def log_gaussian(X, means, covs):
    """log N(x_i | mu_k, Sigma_k) for every point i and component k, shape (n, K)."""
    n, d = X.shape
    out = np.empty((n, len(means)))
    for k, (mu, cov) in enumerate(zip(means, covs)):
        L = np.linalg.cholesky(cov)
        z = np.linalg.solve(L, (X - mu).T)
        log_det = 2 * np.log(np.diag(L)).sum()
        out[:, k] = -0.5 * ((z ** 2).sum(axis=0) + log_det + d * np.log(2 * np.pi))
    return out


def e_step(X, weights, means, covs):
    """Responsibilities r_ik = p(z_i = k | x_i) and the observed log-likelihood."""
    log_joint = np.log(weights) + log_gaussian(X, means, covs)
    log_px = logsumexp(log_joint, axis=1)
    return np.exp(log_joint - log_px[:, None]), log_px.sum()


def m_step(X, resp, ridge):
    n, d = X.shape
    nk = resp.sum(axis=0)
    weights = nk / n
    means = resp.T @ X / nk[:, None]
    covs = np.empty((len(nk), d, d))
    for k in range(len(nk)):
        diff = X - means[k]
        covs[k] = (resp[:, k, None] * diff).T @ diff / nk[k]
        # ridge on the covariance: keeps a component from collapsing onto one point,
        # where the likelihood would go to +infinity
        covs[k] += ridge * np.eye(d)
    return weights, means, covs


def fit_once(X, K, rng, ridge, max_iter=1000, tol=1e-8):
    n, d = X.shape
    # K distinct data points as centres, the overall covariance for every component:
    # a cheap, non-symmetric start (equal centres would already be a fixed point)
    means = X[rng.choice(n, K, replace=False)]
    covs = np.repeat(np.atleast_2d(np.cov(X.T))[None], K, axis=0) + ridge * np.eye(d)
    weights = np.full(K, 1 / K)
    history = []
    for _ in range(max_iter):
        resp, loglik = e_step(X, weights, means, covs)
        history.append(loglik)
        if len(history) > 1 and history[-1] - history[-2] < tol * abs(history[-1]):
            break
        weights, means, covs = m_step(X, resp, ridge)
    return {"weights": weights, "means": means, "covs": covs, "loglik": history[-1], "history": history}


def fit_gmm(X, K, n_init=20, seed=0, ridge_scale=1e-6, max_iter=1000):
    """Best of n_init EM runs (EM only finds a local maximum).

    ridge_scale is relative to the total variance of the data, so the guard does not
    depend on the unit (km/s or redshift).
    """
    X = np.asarray(X, dtype=float)
    if X.ndim == 1:
        X = X[:, None]
    ridge = ridge_scale * np.trace(np.atleast_2d(np.cov(X.T))) / X.shape[1]
    rng = np.random.default_rng(seed)
    runs = [fit_once(X, K, rng, ridge, max_iter) for _ in range(n_init)]
    best = max(runs, key=lambda r: r["loglik"])
    best["all_logliks"] = np.array([r["loglik"] for r in runs])
    return best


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
