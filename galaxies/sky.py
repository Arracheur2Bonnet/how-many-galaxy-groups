"""SDSS sample selection and 3-D positions of the galaxies."""
from pathlib import Path

import numpy as np
import pandas as pd
from astropy.cosmology import Planck18

DATA = Path(__file__).resolve().parents[1] / "data"
C_KMS = 299792.458
WINDOW_CENTRE = (232.5, 30.0)  # RA, Dec of the centre of the Corona Borealis window (deg)


def main_sample(z_min, z_max):
    """Galaxies of the SDSS main sample (Petrosian r < 17.77) in a redshift range, with
    magnitudes corrected for the dust of our own galaxy."""
    df = pd.read_csv(DATA / "sdss_crb.csv")
    gal = df[(df["class"] == "GALAXY") & (df["petroMag_r"] < 17.77) & df["z"].between(z_min, z_max)].copy()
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


def match_clusters(labels, gal, clusters):
    """For every known cluster, is there a found group at its place? And for every found group,
    is there a known cluster at its place?"""
    found = found_groups(labels, gal)
    known = list(zip(clusters["ra"], clusters["dec"], clusters["z"]))
    recovered = np.array([any(is_near(f[0], f[1], f[2], *k) for f in found.values()) for k in known])
    matching = sum(any(is_near(f[0], f[1], f[2], *k) for k in known) for f in found.values())
    return recovered, matching, found
