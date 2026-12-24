"""Part C, complement: sensitivity of HDBSCAN to its two parameters (minimum group size, number of neighbours) and to
the sample (random subsets of 90 % of the galaxies); sensitivity of k-means to its seed.

Same galaxies and squash as part C. Chance levels as in part C (random points of the volume) and in
c_chance.py (random galaxies). Writes results/c_minsize.json.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import HDBSCAN, KMeans

from experiments.c_3d import SQUASH, Z_MAX, Z_MIN, summary
from galaxies.sky import DATA, found_groups, main_sample, match_clusters, near_matrix, positions

ROOT = Path(__file__).resolve().parents[1]
SIZES = [5, 8, 10, 12, 15, 20, 40]
SUBSETS = 20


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
    recovered = lambda labels, g: int(match_clusters(labels, g, abell)[0].sum())
    rng = np.random.default_rng(0)
    subsets = [np.sort(rng.choice(len(gal), int(0.9 * len(gal)), replace=False)) for _ in range(SUBSETS)]
    out["subsets_90"] = [recovered(HDBSCAN(min_cluster_size=10).fit_predict(X[i]), gal.iloc[i].reset_index(drop=True))
                         for i in subsets]
    # min_samples, the number of neighbours of the density estimate, is min_cluster_size by default
    out["by_min_samples"] = {k: recovered(HDBSCAN(min_cluster_size=10, min_samples=k).fit_predict(X), gal)
                             for k in (2, 3, 5, 10, 15, 20, 30)}
    # and with the magnitude limit applied after the dust correction
    full = main_sample(Z_MIN, Z_MAX, dust_corrected_limit=True)
    X_full = positions(full["ra"], full["dec"], full["z"], los_squash=SQUASH)
    out["dust_corrected_limit"] = {"n": len(full), "n_1d": len(main_sample(0.02, 0.13, dust_corrected_limit=True)),
                                   "recovered": recovered(HDBSCAN(min_cluster_size=10).fit_predict(X_full), full)}
    print("min_samples", out["by_min_samples"], "dust-corrected limit", out["dust_corrected_limit"], flush=True)
    out["kmeans_110_by_seed"] = [recovered(KMeans(110, n_init=10, random_state=s).fit_predict(X), gal)
                                 for s in range(10)]
    print("90 % subsets", out["subsets_90"], "k-means seeds", out["kmeans_110_by_seed"], flush=True)
    (ROOT / "results" / "c_minsize.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
