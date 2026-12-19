import numpy as np
from astropy.cosmology import Planck18

from galaxies.sky import is_near, positions, unit_vectors


def test_frame_change_keeps_distances_without_squash():
    rng = np.random.default_rng(0)
    ra, dec, z = rng.uniform(225, 240, 50), rng.uniform(25, 35, 50), rng.uniform(0.05, 0.1, 50)
    direct = Planck18.comoving_distance(z).value[:, None] * unit_vectors(ra, dec)
    framed = positions(ra, dec, z)
    d_direct = np.linalg.norm(direct[:, None] - direct[None], axis=2)
    d_framed = np.linalg.norm(framed[:, None] - framed[None], axis=2)
    np.testing.assert_allclose(d_framed, d_direct, atol=1e-6)


def test_squash_only_shrinks_the_line_of_sight():
    p1 = positions(np.array([232.5]), np.array([30.0]), np.array([0.07]))
    p4 = positions(np.array([232.5]), np.array([30.0]), np.array([0.07]), los_squash=4)
    np.testing.assert_allclose(p4[0, :2], p1[0, :2], atol=1e-9)
    np.testing.assert_allclose(p4[0, 2], p1[0, 2] / 4)


def test_is_near():
    assert is_near(230.68, 27.72, 0.0719, 230.68, 27.72, 0.0720)
    assert not is_near(230.68, 27.72, 0.0719, 230.68, 27.72, 0.0800)   # 2400 km/s apart
    assert not is_near(230.68, 27.72, 0.0719, 232.0, 27.72, 0.0719)    # about 5 Mpc apart on the sky


def test_near_matrix_agrees_with_is_near():
    from galaxies.sky import near_matrix
    rng = np.random.default_rng(1)
    ra, dec, z = rng.uniform(229, 232, 30), rng.uniform(27, 29, 30), rng.uniform(0.07, 0.075, 30)
    m = near_matrix(ra[:10], dec[:10], z[:10], ra[10:], dec[10:], z[10:])
    for i in range(10):
        for j in range(20):
            assert m[i, j] == is_near(ra[10 + j], dec[10 + j], z[10 + j], ra[i], dec[i], z[i])


def test_random_positions_stay_in_the_window():
    from galaxies.sky import random_positions
    ra, dec, z = random_positions(5000, 0.055, 0.095, np.random.default_rng(0))
    assert ra.min() >= 225 and ra.max() <= 240 and dec.min() >= 25 and dec.max() <= 35
    assert z.min() >= 0.055 and z.max() <= 0.095
    # uniform in volume: more positions far away than near
    assert (z > 0.075).mean() > 0.55
