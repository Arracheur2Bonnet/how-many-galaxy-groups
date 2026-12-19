import numpy as np
from sklearn.linear_model import HuberRegressor

from galaxies.robust import huber_irls


def data_with_outliers(n=500, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 2))
    y = 1.0 + 2.0 * X[:, 0] - 1.0 * X[:, 1] + rng.normal(0, 0.1, n)
    y[:25] += 5.0  # 5 % gross errors, all on the same side
    return X, y


def test_resists_outliers_where_least_squares_does_not():
    X, y = data_with_outliers()
    beta, weights = huber_irls(X, y)
    ols = np.linalg.lstsq(np.column_stack([np.ones(len(X)), X]), y, rcond=None)[0]
    truth = np.array([1.0, 2.0, -1.0])
    assert np.abs(beta - truth).max() < 0.05
    assert abs(ols[0] - truth[0]) > 0.2
    assert weights[:25].max() < 0.2 and np.median(weights[25:]) == 1.0


def test_huge_delta_is_least_squares():
    X, y = data_with_outliers()
    beta, _ = huber_irls(X, y, delta=1e9)
    ols = np.linalg.lstsq(np.column_stack([np.ones(len(X)), X]), y, rcond=None)[0]
    np.testing.assert_allclose(beta, ols, atol=1e-10)


def test_close_to_sklearn_huber():
    X, y = data_with_outliers()
    beta, _ = huber_irls(X, y)
    ref = HuberRegressor(epsilon=1.345, alpha=0.0).fit(X, y)
    np.testing.assert_allclose(beta, np.r_[ref.intercept_, ref.coef_], atol=0.02)
