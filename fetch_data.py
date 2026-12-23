"""Download the two public datasets of the project into data/.

    python fetch_data.py

- data/roeder_galaxies.csv : the 82 velocities of Roeder (1990), from Rdatasets (MASS::galaxies),
                             with the typo of its 78th value corrected
- data/sdss_crb.csv        : every SDSS DR18 object with a reliable spectroscopic redshift in the
                             Corona Borealis window (RA 225-240 deg, Dec 25-35 deg), with photometry
- data/abell_crb.csv       : known Abell clusters of the window (position, redshift), from NASA/IPAC NED,
                             used only to check the clusters found in part C
"""
import io
import json
import time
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
ORDER BY s.specobjid
"""


def skyserver(query):
    url = SKYSERVER + "?" + urllib.parse.urlencode({"cmd": " ".join(query.split()), "format": "csv"})
    with urllib.request.urlopen(url, timeout=300) as response:
        text = response.read().decode()
    # the service puts a '#Table1' line before the header
    return pd.read_csv(io.StringIO(text), comment="#")


NED_LOOKUP = "https://ned.ipac.caltech.edu/srs/ObjectLookup"


def abell_clusters(numbers):
    rows = []
    for number in numbers:
        payload = urllib.parse.urlencode({"json": json.dumps({"name": {"v": f"Abell {number}"}})}).encode()
        with urllib.request.urlopen(NED_LOOKUP, data=payload, timeout=60) as response:
            found = json.loads(response.read().decode()).get("Preferred", {})
        pos, redshift = found.get("Position"), found.get("Redshift") or {}
        if pos and redshift.get("Value") is not None:
            rows.append({"name": f"Abell {number}", "ra": pos["RA"], "dec": pos["Dec"], "z": redshift["Value"]})
        time.sleep(0.2)  # be gentle with the service
    df = pd.DataFrame(rows)
    return df[df["ra"].between(225, 240) & df["dec"].between(25, 35)]


def main():
    DATA.mkdir(exist_ok=True)
    roeder = pd.read_csv(ROEDER_URL).rename(columns={"dat": "velocity_kms"})[["velocity_kms"]]
    # typo of the MASS dataset, given on its help page: the 78th velocity should be 26960
    assert roeder.loc[77, "velocity_kms"] == 26690
    roeder.loc[77, "velocity_kms"] = 26960
    roeder.to_csv(DATA / "roeder_galaxies.csv", index=False)
    crb = skyserver(CRB_QUERY)
    crb.to_csv(DATA / "sdss_crb.csv", index=False)
    # the Abell numbers of this part of the sky (RA 15h00 to 16h00) lie between about 2020 and 2175
    abell = abell_clusters(range(2020, 2176))
    abell.to_csv(DATA / "abell_crb.csv", index=False)
    print(f"Roeder: {len(roeder)} galaxies; SDSS window: {len(crb)} objects; Abell clusters: {len(abell)}")
    print(crb["class"].value_counts().to_string())


if __name__ == "__main__":
    main()
