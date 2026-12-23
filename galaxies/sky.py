"""SDSS sample selection and 3-D positions of the galaxies."""
from pathlib import Path

import numpy as np
import pandas as pd
from astropy.cosmology import Planck18

DATA = Path(__file__).resolve().parents[1] / "data"
C_KMS = 299792.458
WINDOW_CENTRE = (232.5, 30.0)  # RA, Dec of the centre of the Corona Borealis window (deg)


def main_sample(z_min, z_max, dust_corrected_limit=False):
    """Galaxies of the SDSS main sample (Petrosian r < 17.77) in a redshift range, with
    magnitudes corrected for the dust of our own galaxy. The limit itself is applied to the magnitude before
    this correction; the official SDSS definition applies it after (dust_corrected_limit=True, 6 % more galaxies)."""
    # sorted, because HDBSCAN and the saved labels depend on the order of the rows
    df = pd.read_csv(DATA / "sdss_crb.csv").sort_values("specobjid")
    limit = df["petroMag_r"] - df["extinction_r"] * dust_corrected_limit
    gal = df[(df["class"] == "GALAXY") & (limit < 17.77) & df["z"].between(z_min, z_max)].copy()
    for band, ext in zip(["u", "g", "r", "i", "zmag"], ["u", "g", "r", "i", "z"]):
        gal[band + "0"] = gal[band] - gal["extinction_" + ext]
    gal["u_r"] = gal["u0"] - gal["r0"]
    gal["M_r"] = gal["r0"] - Planck18.distmod(gal["z"].to_numpy()).value
    return gal.reset_index(drop=True)


def unit_vectors(ra, dec):
    ra, dec = np.radians(ra), np.radians(dec)
    return np.column_stack([np.cos(dec) * np.cos(ra), np.cos(dec) * np.sin(ra), np.sin(dec)])


def positions(ra, dec, z, los_squash=1.0):
    """Comoving positions (Mpc) in a frame aligned with the centre of the window:
    two transverse axes and the line of sight, the last one divided by `los_squash`.

    Inside a cluster the galaxies move fast, which stretches the cluster along the line of sight
    in redshift space; squashing that axis is a way to make the distance fit the clusters.
    """
    los = unit_vectors(*WINDOW_CENTRE)[0]
    e1 = np.cross([0.0, 0.0, 1.0], los)
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(los, e1)
    r = Planck18.comoving_distance(np.asarray(z)).value[:, None] * unit_vectors(ra, dec)
    return np.column_stack([r @ e1, r @ e2, (r @ los) / los_squash])


def is_near(ra1, dec1, z1, ra2, dec2, z2, max_transverse_mpc=2.0, max_dv_kms=1500.0):
    """Same structure: within 2 Mpc on the sky and 1500 km/s along the line of sight."""
    cos_sep = np.clip(unit_vectors(ra1, dec1)[0] @ unit_vectors(ra2, dec2)[0], -1, 1)
    transverse = Planck18.comoving_distance(z2).value * np.arccos(cos_sep)
    return transverse < max_transverse_mpc and abs(z1 - z2) * C_KMS / (1 + z2) < max_dv_kms


def found_groups(labels, gal):
    """Centre (mean RA, mean Dec, median z) and size of every group; label -1 is noise."""
    return {label: (gal["ra"][labels == label].mean(), gal["dec"][labels == label].mean(),
                    gal["z"][labels == label].median(), int((labels == label).sum()))
            for label in set(labels) - {-1}}


def near_matrix(known_ra, known_dec, known_z, ra, dec, z, max_transverse_mpc=2.0, max_dv_kms=1500.0):
    """is_near for every pair (known position i, group centre j), vectorised."""
    known_ra, known_dec, known_z = map(np.atleast_1d, (known_ra, known_dec, known_z))
    ra, dec, z = map(np.atleast_1d, (ra, dec, z))
    cos_sep = np.clip(unit_vectors(known_ra, known_dec) @ unit_vectors(ra, dec).T, -1, 1)
    transverse = Planck18.comoving_distance(known_z).value[:, None] * np.arccos(cos_sep)
    dv = np.abs(z[None, :] - known_z[:, None]) * C_KMS / (1 + known_z[:, None])
    return (transverse < max_transverse_mpc) & (dv < max_dv_kms)


def match_clusters(labels, gal, clusters):
    """For every known cluster, is there a found group at its place? And for every found group,
    is there a known cluster at its place?"""
    found = found_groups(labels, gal)
    if not found:
        return np.zeros(len(clusters), bool), 0, found
    centres = np.array(list(found.values()))
    near = near_matrix(clusters["ra"], clusters["dec"], clusters["z"], centres[:, 0], centres[:, 1], centres[:, 2])
    return near.any(axis=1), int(near.any(axis=0).sum()), found


def random_positions(n, z_min, z_max, rng):
    """Positions drawn uniformly in the comoving volume of the window."""
    ra = rng.uniform(225, 240, n)
    dec = np.degrees(np.arcsin(rng.uniform(np.sin(np.radians(25)), np.sin(np.radians(35)), n)))
    d_min, d_max = Planck18.comoving_distance([z_min, z_max]).value
    d = rng.uniform(d_min ** 3, d_max ** 3, n) ** (1 / 3)   # uniform in volume: density of d grows as d^2
    grid = np.linspace(z_min, z_max, 2000)
    z = np.interp(d, Planck18.comoving_distance(grid).value, grid)
    return ra, dec, z


def chance_recovered(found, z_min, z_max, n_known=10, draws=1000, seed=0):
    """Mean number of n_known random positions that the found groups 'recover': the chance level."""
    if not found:
        return 0.0
    rng = np.random.default_rng(seed)
    centres = np.array(list(found.values()))
    ra, dec, z = random_positions(n_known * draws, z_min, z_max, rng)
    hits = near_matrix(ra, dec, z, centres[:, 0], centres[:, 1], centres[:, 2]).any(axis=1)
    return float(hits.reshape(draws, n_known).sum(axis=1).mean())
