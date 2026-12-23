"""Part C, complement: DBSCAN and single linkage for a range of eps, at the line-of-sight squash of part C.

Is there an eps that finds the Abell clusters? Writes results/c_eps_sweep.json.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage
from sklearn.cluster import DBSCAN

from galaxies.sky import DATA, main_sample, positions
from experiments.c_3d import MIN_PTS, Z_MAX, Z_MIN, summary

ROOT = Path(__file__).resolve().parents[1]
EPS = [1.0, 1.1, 1.2, 1.3, 1.4, 1.5, 1.6, 1.8, 2.0, 2.5, 3.0, 3.5, 4.0, 4.94]


def main():
    squash = json.loads((ROOT / "results" / "c_3d.json").read_text())["squash_chosen"]
    gal = main_sample(Z_MIN, Z_MAX)
    abell = pd.read_csv(DATA / "abell_crb.csv")
    abell = abell[abell["z"].between(Z_MIN + 0.005, Z_MAX - 0.005)].reset_index(drop=True)
    X = positions(gal["ra"], gal["dec"], gal["z"], los_squash=squash)
    tree = linkage(X, "single")
    out = {}
    for eps in EPS:
        fof = fcluster(tree, t=eps, criterion="distance")
        counts = np.bincount(fof)
        single = np.where(counts[fof] >= MIN_PTS, fof, -1)
        out[eps] = {"dbscan": summary(DBSCAN(eps=eps, min_samples=MIN_PTS).fit_predict(X), gal, abell),
                    "single_linkage": summary(single, gal, abell),
                    "largest_dbscan_group_share": None}
        lab = DBSCAN(eps=eps, min_samples=MIN_PTS).fit_predict(X)
        if (lab >= 0).any():
            out[eps]["largest_dbscan_group_share"] = float(np.bincount(lab[lab >= 0]).max() / len(lab))
        d, s = out[eps]["dbscan"], out[eps]["single_linkage"]
        print(f"eps={eps:4.2f}  DBSCAN: {d['n_clusters']:3d} groups, noise {d['noise_share']:.2f}, "
              f"Abell {d['abell_recovered']}/10, largest {out[eps]['largest_dbscan_group_share']}  |  "
              f"single: {s['n_clusters']:3d} groups, Abell {s['abell_recovered']}/10", flush=True)
    (ROOT / "results" / "c_eps_sweep.json").write_text(json.dumps({"squash": squash, "sweep": out}, indent=2))


if __name__ == "__main__":
    main()
