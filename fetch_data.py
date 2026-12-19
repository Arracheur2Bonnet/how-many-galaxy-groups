"""Download the two public datasets of the project into data/.

    python fetch_data.py

- data/roeder_galaxies.csv : the 82 velocities of Roeder (1990), from Rdatasets (MASS::galaxies)
- data/sdss_crb.csv        : every SDSS DR18 object with a reliable spectroscopic redshift in the
                             Corona Borealis window (RA 225-240 deg, Dec 25-35 deg), with photometry
"""
import io
import urllib.parse
import urllib.request
from pathlib import Path

import pandas as pd

DATA = Path(__file__).parent / "data"
ROEDER_URL = "https://vincentarelbundock.github.io/Rdatasets/csv/MASS/galaxies.csv"
SKYSERVER = "https://skyserver.sdss.org/dr18/SkyServerWS/SearchTools/SqlSearch"

# SpecObj keeps only the primary spectrum of each object; zWarning = 0 means a reliable redshift.
CRB_QUERY = """
SELECT s.specobjid, s.ra, s.dec, s.z, s.zErr, s.class, s.subClass, s.plate, s.mjd, s.fiberid,
       p.modelMag_u AS u, p.modelMag_g AS g, p.modelMag_r AS r, p.modelMag_i AS i, p.modelMag_z AS zmag,
       p.petroMag_r, p.extinction_u, p.extinction_g, p.extinction_r, p.extinction_i, p.extinction_z
FROM SpecObj s JOIN PhotoObj p ON s.bestobjid = p.objid
WHERE s.zWarning = 0 AND s.ra BETWEEN 225 AND 240 AND s.dec BETWEEN 25 AND 35
"""


def skyserver(query):
    url = SKYSERVER + "?" + urllib.parse.urlencode({"cmd": " ".join(query.split()), "format": "csv"})
    with urllib.request.urlopen(url, timeout=300) as response:
        text = response.read().decode()
    # the service puts a '#Table1' line before the header
    return pd.read_csv(io.StringIO(text), comment="#")


def main():
    DATA.mkdir(exist_ok=True)
    roeder = pd.read_csv(ROEDER_URL).rename(columns={"dat": "velocity_kms"})[["velocity_kms"]]
    roeder.to_csv(DATA / "roeder_galaxies.csv", index=False)
    crb = skyserver(CRB_QUERY)
    crb.to_csv(DATA / "sdss_crb.csv", index=False)
    print(f"Roeder: {len(roeder)} galaxies; SDSS window: {len(crb)} objects")
    print(crb["class"].value_counts().to_string())


if __name__ == "__main__":
    main()
