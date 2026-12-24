"""Part B, complement: chance level for the match between the 1-D components and the Abell clusters.

Some of the components chosen by BIC have the velocity width of a rich cluster; a component matches an Abell
cluster when its mean is within 1,500 km/s of the cluster's velocity (the criterion of part C along the line
of sight). How many of these means would match by chance, if drawn uniformly over the velocity range or drawn
like the galaxies (which crowd around the clusters)? Needs results/b_sdss_1d.json. Writes results/b_chance_1d.json.
"""
import json
from math import comb
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.b_sdss_1d import Z_MAX, Z_MIN, load_velocities
from galaxies.sky import C_KMS, DATA

ROOT = Path(__file__).resolve().parents[1]
MAX_DV = 1.5             # 1000 km/s
CLUSTER_SD = (0.6, 0.9)  # 1000 km/s: the width of a rich cluster


def at_least(k, n, p):
    return sum(comb(n, j) * p ** j * (1 - p) ** (n - j) for j in range(k, n + 1))


def main():
    b = json.loads((ROOT / "results" / "b_sdss_1d.json").read_text())
    comps = b["components_full"][str(b["best_full"]["bic"])]
    means = np.array([c["mean_1000kms"] for c in comps if CLUSTER_SD[0] <= c["sd_1000kms"] <= CLUSTER_SD[1]])
    abell = pd.read_csv(DATA / "abell_crb.csv")
    v_abell = abell.loc[abell["z"].between(Z_MIN, Z_MAX), "z"].to_numpy() * C_KMS / 1000
    near = lambda v: (np.abs(np.asarray(v)[:, None] - v_abell[None, :]) <= MAX_DV).any(axis=1)
    matched = int(near(means).sum())

    grid = np.linspace(Z_MIN * C_KMS / 1000, Z_MAX * C_KMS / 1000, 200001)
    p_uniform = float(near(grid).mean())     # share of the velocity range within 1,500 km/s of an Abell cluster
    p_galaxies = float(near(load_velocities()).mean())
    n = len(means)
    out = {"n_cluster_width": n, "matched": matched, "means_1000kms": means.tolist(), "n_abell": len(v_abell),
           "p_uniform": p_uniform, "expected_uniform": n * p_uniform,
           "p_at_least_matched_uniform": at_least(matched, n, p_uniform),
           "p_galaxies": p_galaxies, "expected_galaxies": n * p_galaxies,
           "p_at_least_matched_galaxies": at_least(matched, n, p_galaxies)}
    print(json.dumps(out, indent=2))
    (ROOT / "results" / "b_chance_1d.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
