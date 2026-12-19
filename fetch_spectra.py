"""Download SDSS spectra of a random set of main-sample galaxies and put them on one rest-frame grid.

    python fetch_spectra.py

Writes data/spectra.npz: flux (n_galaxies, n_wavelengths), the rest-frame wavelength grid (Angstrom) and the
specobjid of every row. About 1500 files of 170 kB are downloaded from the SDSS Science Archive Server.
"""
import io
import urllib.request
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from astropy.io import fits

from galaxies.sky import DATA, main_sample

N_SPECTRA = 1500
MIRRORS = ["https://dr18.sdss.org/sas/dr18/spectro/sdss/redux/26/spectra/lite/{plate:04d}/spec-{plate:04d}-{mjd}-{fiber:04d}.fits",
           "https://data.sdss.org/sas/dr17/sdss/spectro/redux/26/spectra/lite/{plate:04d}/spec-{plate:04d}-{mjd}-{fiber:04d}.fits"]
# rest-frame range covered by every galaxy of 0.02 < z < 0.13 (SDSS observes 3800 to 9200 Angstrom)
GRID = np.arange(3700, 8000, 2.0)


def rest_frame_flux(content, z):
    data = fits.open(io.BytesIO(content))[1].data
    wave_rest = 10 ** data["loglam"] / (1 + z)
    flux = np.interp(GRID, wave_rest, data["flux"], left=np.nan, right=np.nan)
    bad = np.interp(GRID, wave_rest, (data["ivar"] <= 0).astype(float)) > 0
    flux[bad] = np.nan
    return flux


def download(g):
    for mirror in MIRRORS:
        try:
            with urllib.request.urlopen(mirror.format(plate=g.plate, mjd=g.mjd, fiber=g.fiberid), timeout=30) as resp:
                return g.specobjid, rest_frame_flux(resp.read(), g.z)
        except OSError:  # this mirror failed: try the next one
            continue
    return g.specobjid, None


def main():
    gal = main_sample(0.02, 0.13)
    # spectra of the SDSS-I/II spectrograph only (plates up to 3006), all in the run2d 26 reduction
    gal = gal[gal["plate"] <= 3006].sample(N_SPECTRA, random_state=0)
    with ThreadPoolExecutor(4) as pool:  # a few parallel downloads, not more
        results = list(pool.map(download, gal.itertuples()))
    ok = [(i, f) for i, f in results if f is not None]
    print(f"{len(ok)} spectra saved, {len(results) - len(ok)} failed")
    np.savez_compressed(DATA / "spectra.npz", flux=np.array([f for _, f in ok]), wavelength=GRID,
                        specobjid=np.array([i for i, _ in ok]))


if __name__ == "__main__":
    main()
