import numpy as np
import pytest
from sklearn.decomposition import NMF

from galaxies.nmf import divergence, heldout_error, nmf


def low_rank(n=60, p=80, r=3, seed=0):
    rng = np.random.default_rng(seed)
    return rng.gamma(2.0, 1.0, (n, r)) @ rng.gamma(2.0, 1.0, (r, p))


@pytest.mark.parametrize("loss", ["frobenius", "kl"])
def test_divergence_never_increases(loss):
    _, _, history = nmf(low_rank(), 3, loss=loss, n_iter=300, track=True)
    assert np.all(np.diff(history) <= 1e-9 * history[0])


@pytest.mark.parametrize("loss", ["frobenius", "kl"])
def test_factors_stay_non_negative(loss):
    W, H, _ = nmf(low_rank(), 3, loss=loss, n_iter=50)
    assert W.min() >= 0 and H.min() >= 0


def test_as_good_as_sklearn_on_frobenius():
    V = low_rank()
    W, H, _ = nmf(V, 3, n_iter=2000)
    ref = NMF(3, solver="mu", init="random", max_iter=2000, tol=1e-10, random_state=0).fit(V)
    ours = divergence(V, W @ H, np.ones_like(V), "frobenius")
    theirs = 0.5 * ref.reconstruction_err_ ** 2
    assert ours <= theirs * 1.05


def test_masked_entries_do_not_drive_the_fit():
    V = low_rank()
    M = np.ones_like(V)
    corrupted = V.copy()
    corrupted[:5, :5] = 1e6       # absurd values, but masked
    M[:5, :5] = 0
    W, H, _ = nmf(corrupted, 3, M=M, n_iter=1000)
    assert np.abs(W @ H - V)[:5, :5].mean() < 0.2 * V.mean()   # completed close to the truth


def test_heldout_error_prefers_the_true_rank_over_rank_one():
    V = low_rank()
    M = np.ones_like(V)
    assert heldout_error(V, 3, M, n_iter=1000) < heldout_error(V, 1, M, n_iter=1000)
