import numpy as np
import pytest
from sklearn.mixture import GaussianMixture

from galaxies.em import criteria, drop_start, fit_gmm, mixture_logpdf, n_parameters, split_start


def three_bumps(n=600, seed=1):
    rng = np.random.default_rng(seed)
    return np.concatenate([rng.normal(10, 0.5, n // 6), rng.normal(20, 1.5, n // 2), rng.normal(32, 1.0, n // 3)])


def test_loglik_never_decreases():
    model = fit_gmm(three_bumps(), K=3, n_init=5)
    h = model["history"]
    assert np.all(np.diff(h) >= -1e-8 * abs(h[-1]))


def test_matches_sklearn_1d():
    x = three_bumps()
    ours = fit_gmm(x, K=3, n_init=10, floor_scale=1e-10)
    ref = GaussianMixture(3, n_init=10, random_state=0, tol=1e-10, reg_covar=1e-12).fit(x[:, None])
    assert ours["loglik"] == pytest.approx(ref.score(x[:, None]) * len(x), rel=1e-6)
    np.testing.assert_allclose(np.sort(ours["means"].ravel()), np.sort(ref.means_.ravel()), rtol=1e-4)
    np.testing.assert_allclose(np.sort(ours["weights"]), np.sort(ref.weights_), atol=1e-4)


def test_matches_sklearn_2d_full_covariance():
    rng = np.random.default_rng(2)
    X = np.vstack([rng.multivariate_normal([0, 0], [[1, 0.8], [0.8, 1]], 300),
                   rng.multivariate_normal([5, 1], [[0.5, 0], [0, 2]], 200)])
    ours = fit_gmm(X, K=2, n_init=10, floor_scale=1e-10)
    ref = GaussianMixture(2, n_init=10, random_state=0, tol=1e-10, reg_covar=1e-12).fit(X)
    assert ours["loglik"] == pytest.approx(ref.score(X) * len(X), rel=1e-6)


def test_criteria_match_sklearn_convention():
    x = three_bumps()[:, None]
    ref = GaussianMixture(3, n_init=5, random_state=0, tol=1e-10, reg_covar=1e-12).fit(x)
    assert n_parameters(3, 1) == ref._n_parameters()
    c = criteria(ref.score(x) * len(x), K=3, d=1, n=len(x))
    assert c["bic"] == pytest.approx(ref.bic(x))
    assert c["aic"] == pytest.approx(ref.aic(x))


def test_held_out_density_integrates_to_one():
    model = fit_gmm(three_bumps(), K=3, n_init=3)
    grid = np.linspace(0, 45, 20001)
    assert np.trapezoid(np.exp(mixture_logpdf(grid, model)), grid) == pytest.approx(1, abs=1e-4)


def test_floor_prevents_collapse():
    # a duplicated point attracts a component whose variance would go to zero without the floor
    x = np.concatenate([three_bumps(60), np.full(3, 15.0)])
    model = fit_gmm(x, K=6, n_init=20)
    assert np.isfinite(model["loglik"])
    assert model["covs"].min() > 0


def test_path_loglik_increases_with_k():
    from galaxies.em import fit_path
    x = three_bumps(2000)
    fits = fit_path(x, range(1, 13), n_init=1)
    logliks = [fits[K]["loglik"] for K in range(1, 13)]
    # tolerance: EM stops when it gains less than 1e-7 per point
    assert np.all(np.diff(logliks) > -1e-6 * len(x)), np.diff(logliks)


def test_floor_keeps_em_monotone_on_collapsing_data():
    # with a strong floor and a duplicated point, a ridge made the plain log-likelihood dip; the floor must not
    x = np.concatenate([three_bumps(300), np.full(5, 15.0)])
    model = fit_gmm(x, K=6, n_init=10, floor_scale=1e-2)
    h = model["history"]
    assert np.all(np.diff(h) >= -1e-9 * abs(h[-1]))
    eig = np.linalg.eigvalsh(model["covs"])
    assert eig.min() >= 1e-2 * np.var(x, ddof=1) * (1 - 1e-9)


def test_split_and_drop_starts_undo_each_other():
    X = np.random.default_rng(0).normal(size=(300, 2)) + np.repeat([[0, 0], [6, 0], [0, 6]], 100, axis=0)
    fit = fit_gmm(X, 3, n_init=5)
    weights, means, covs = split_start(fit, 0.0, k=1)
    assert len(weights) == 4 and np.isclose(weights.sum(), 1)
    back = drop_start({"weights": weights, "means": means, "covs": covs}, 3)
    assert np.isclose(back[0].sum(), 1)
    assert {tuple(m) for m in back[1].round(9)} == {tuple(m) for m in fit["means"].round(9)}
