"""Weighted non-negative matrix factorization V ~ W H with the multiplicative updates of Lee and Seung (2001).

A weight matrix M (0 or 1 here) says which entries count: a missing pixel of a spectrum gets M = 0,
and so does a pixel hidden on purpose to score a rank on entries the fit has not seen.
"""
import numpy as np

EPS = 1e-12  # keeps every denominator away from 0


def nmf(V, r, M=None, loss="frobenius", n_iter=500, seed=0, track=False):
    """Returns W, H and the divergence after every iteration if track, else only the final one."""
    V = np.nan_to_num(np.asarray(V, dtype=float))
    M = np.ones_like(V) if M is None else M.astype(float)
    MV = M * V  # fixed: computed once
    rng = np.random.default_rng(seed)
    scale = np.sqrt(V[M > 0].mean() / r)
    W = rng.uniform(0.5, 1.5, (V.shape[0], r)) * scale
    H = rng.uniform(0.5, 1.5, (r, V.shape[1])) * scale
    history = []
    for _ in range(n_iter):
        if loss == "frobenius":
            # gradient split into its positive and negative parts; their ratio keeps W and H non-negative
            H *= (W.T @ MV) / (W.T @ (M * (W @ H)) + EPS)
            W *= (MV @ H.T) / ((M * (W @ H)) @ H.T + EPS)
        else:  # generalized Kullback-Leibler divergence
            H *= (W.T @ (MV / (W @ H + EPS))) / (W.T @ M + EPS)
            W *= ((MV / (W @ H + EPS)) @ H.T) / (M @ H.T + EPS)
        if track:
            history.append(divergence(V, W @ H, M, loss))
    if not track:
        history.append(divergence(V, W @ H, M, loss))
    return W, H, np.array(history)


def divergence(V, WH, M, loss):
    if loss == "frobenius":
        return 0.5 * float((M * (V - WH) ** 2).sum())
    ratio = np.where(V > 0, V / (WH + EPS), 1.0)
    return float((M * (np.where(V > 0, V * np.log(ratio), 0.0) - V + WH)).sum())


def heldout_error(V, r, M, hide=0.1, loss="frobenius", n_iter=500, seed=0):
    """Mean divergence per hidden entry after fitting on the other entries."""
    rng = np.random.default_rng(seed)
    hidden = (rng.random(V.shape) < hide) & (M > 0)
    W, H, _ = nmf(V, r, M * ~hidden, loss, n_iter, seed)
    return divergence(np.nan_to_num(V), W @ H, hidden.astype(float), loss) / hidden.sum()
