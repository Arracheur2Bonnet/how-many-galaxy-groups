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
PASSES = 6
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
            with urllib.request.urlopen(mirror.format(plate=g.plate, mjd=g.mjd, fiber=g.fiberid), timeout=60) as resp:
                return g.specobjid, rest_frame_flux(resp.read(), g.z)
        except OSError:  # this mirror failed: try the next one
            continue
    return g.specobjid, None


def main():
    gal = main_sample(0.02, 0.13)
    # spectra of the SDSS-I/II spectrograph only (plates up to 3006), all in the run2d 26 reduction
    gal = gal[gal["plate"] <= 3006].sample(N_SPECTRA, random_state=0)
    # the archive drops connections when it is busy: spectra already on disk are kept, only the others are asked again
    path, have = DATA / "spectra.npz", {}
    if path.exists():
        old = np.load(path)
        have = dict(zip(old["specobjid"].tolist(), old["flux"]))
    for attempt in range(PASSES):
        missing = gal[~gal["specobjid"].isin(list(have))]
        if missing.empty:
            break
        print(f"pass {attempt + 1}: {len(missing)} spectra to download", flush=True)
        with ThreadPoolExecutor(4) as pool:  # a few parallel downloads, not more
            have.update({i: f for i, f in pool.map(download, missing.itertuples()) if f is not None})
        ok = [i for i in gal["specobjid"] if i in have]  # always in the order of the sample
        np.savez_compressed(path, flux=np.array([have[i] for i in ok]), wavelength=GRID, specobjid=np.array(ok))
    print(f"{sum(i in have for i in gal['specobjid'])} spectra of {len(gal)} on disk")


if __name__ == "__main__":
    main()
