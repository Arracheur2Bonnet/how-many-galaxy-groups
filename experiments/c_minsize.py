"""Part C, complement: sensitivity of HDBSCAN to its only parameter, the minimum group size.

Same galaxies and squash as part C. Chance levels as in part C (random points of the volume) and in
c_chance.py (random galaxies). Writes results/c_minsize.json.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import HDBSCAN

from experiments.c_3d import SQUASH, Z_MAX, Z_MIN, summary
from galaxies.sky import DATA, found_groups, main_sample, near_matrix, positions

ROOT = Path(__file__).resolve().parents[1]
SIZES = [5, 10, 20, 40]


def chance_galaxies(found, gal, n_known, draws=1000, seed=0):
    pool = np.where(gal["z"].between(Z_MIN + 0.005, Z_MAX - 0.005).to_numpy())[0]
    idx = np.random.default_rng(seed).choice(pool, size=(draws, n_known))
    centres = np.array(list(found.values()))
    g = gal.iloc[idx.ravel()]
    hits = near_matrix(g["ra"].to_numpy(), g["dec"].to_numpy(), g["z"].to_numpy(),
                       centres[:, 0], centres[:, 1], centres[:, 2]).any(axis=1)
    return float(hits.reshape(draws, n_known).sum(axis=1).mean())


def main():
    gal = main_sample(Z_MIN, Z_MAX)
    abell = pd.read_csv(DATA / "abell_crb.csv")
    abell = abell[abell["z"].between(Z_MIN + 0.005, Z_MAX - 0.005)].reset_index(drop=True)
    X = positions(gal["ra"], gal["dec"], gal["z"], los_squash=SQUASH)
    out = {}
    for m in SIZES:
        labels = HDBSCAN(min_cluster_size=m).fit_predict(X)
        s = summary(labels, gal, abell)
        s["chance_galaxies"] = chance_galaxies(found_groups(labels, gal), gal, len(abell))
        out[m] = s
        print(m, s["n_clusters"], round(s["noise_share"], 2), s["abell_recovered"], s["chance_recovered"],
              s["chance_galaxies"], flush=True)
    (ROOT / "results" / "c_minsize.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
