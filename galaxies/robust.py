"""Linear regression with the Huber loss, fitted by iteratively reweighted least squares (IRLS)."""
import numpy as np


def huber_irls(X, y, delta=1.345, n_iter=100, tol=1e-8):
    """Returns the coefficients (intercept first) and the final weight of every point.

    delta is in units of the residual scale, re-estimated at every step by the median absolute
    deviation, so that it does not depend on the unit of y. With delta = 1.345 the estimator keeps
    95 % efficiency when the noise is Gaussian.
    """
    A = np.column_stack([np.ones(len(X)), X])
    beta = np.linalg.lstsq(A, y, rcond=None)[0]   # start from least squares
    weights = np.ones(len(y))
    for _ in range(n_iter):
        resid = y - A @ beta
        scale = 1.4826 * np.median(np.abs(resid - np.median(resid)))
        u = np.abs(resid) / (delta * scale)
        # Huber weight omega(e) = rho'(e) / e: 1 for small residuals, delta / |e| beyond
        weights = np.where(u <= 1, 1.0, 1.0 / np.maximum(u, 1e-12))
        sw = np.sqrt(weights)
        new = np.linalg.lstsq(A * sw[:, None], y * sw, rcond=None)[0]
        if np.max(np.abs(new - beta)) < tol * (1 + np.max(np.abs(beta))):
            beta = new
            break
        beta = new
    return beta, weights


def predict(beta, X):
    return beta[0] + X @ beta[1:]
