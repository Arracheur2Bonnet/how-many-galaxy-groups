"""Part C: where are the groups in 3-D? Density-based, hierarchical, partitional and mixture
clustering of the galaxies of the Corona Borealis supercluster, checked against the known Abell clusters.

The line-of-sight squash is fixed in advance by the physics (SQUASH); the Abell clusters only score the
groups, except for the two "tuned" rows, whose eps was chosen on them (results/c_eps_sweep.json) and whose
scores are therefore optimistic. A chance level is given for every method. Writes results/c_3d.json and
results/c_labels.npz.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage
from sklearn.cluster import DBSCAN, HDBSCAN, KMeans
from sklearn.neighbors import NearestNeighbors

from galaxies.em import criteria, fit_path, predict_proba
from galaxies.sky import DATA, chance_recovered, main_sample, match_clusters, positions

ROOT = Path(__file__).resolve().parents[1]
Z_MIN, Z_MAX = 0.05, 0.10
SQUASHES = [1, 2, 3, 4, 5, 6, 7, 8, 12]
# A velocity dispersion of about 600 km/s spreads a cluster over 600 / H0 ~ 9 Mpc along the line of sight,
# against 1 to 2 Mpc across it: a ratio near 6. The other values are only a sensitivity study.
SQUASH = 6
MIN_PTS = 10
TUNED_EPS = {"DBSCAN, eps = 1.5 Mpc (tuned)": 1.5, "single linkage (FoF), eps = 1 Mpc (tuned)": 1.0}
M_R_LIMIT = -20.6  # faintest absolute magnitude seen at z = 0.10 with r < 17.77: a volume-limited sample


def knee_eps(X, k=MIN_PTS):
    """eps read off the sorted k-NN distance curve, as in the lecture: the point of the curve
    farthest from the chord joining its two ends (where it bends upwards)."""
    dist = np.sort(NearestNeighbors(n_neighbors=k + 1).fit(X).kneighbors(X)[0][:, -1])
    t = np.linspace(0, 1, len(dist))
    y = (dist - dist[0]) / (dist[-1] - dist[0])
    return float(dist[np.argmax(t - y)]), dist


def summary(labels, gal, clusters):
    recovered, matching, found = match_clusters(labels, gal, clusters)
    sizes = [f[3] for f in found.values()]
    return {"n_clusters": len(found), "noise_share": float(np.mean(labels == -1)),
            "abell_recovered": int(recovered.sum()), "abell_total": len(clusters),
            "found_matching_an_abell": int(matching), "median_size": float(np.median(sizes)) if sizes else 0.0,
            "recovered_names": clusters["name"][recovered].tolist(),
            "chance_recovered": chance_recovered(found, Z_MIN + 0.005, Z_MAX - 0.005, n_known=len(clusters))}


def single_linkage(X, eps):
    # single linkage cut at the linking length eps is the astronomers' friends-of-friends;
    # groups smaller than MIN_PTS are called noise so that it compares with DBSCAN
    fof = fcluster(linkage(X, "single"), t=eps, criterion="distance")
    counts = np.bincount(fof)
    return np.where(counts[fof] >= MIN_PTS, fof, -1)


def main():
    gal = main_sample(Z_MIN, Z_MAX)
    abell = pd.read_csv(DATA / "abell_crb.csv")
    abell = abell[abell["z"].between(Z_MIN + 0.005, Z_MAX - 0.005)].reset_index(drop=True)

    # 1. sensitivity to the squash of the line of sight
    by_squash = {}
    for s in SQUASHES:
        X = positions(gal["ra"], gal["dec"], gal["z"], los_squash=s)
        eps, _ = knee_eps(X)
        by_squash[s] = {"eps": eps,
                        "dbscan": summary(DBSCAN(eps=eps, min_samples=MIN_PTS).fit_predict(X), gal, abell),
                        "hdbscan": summary(HDBSCAN(min_cluster_size=MIN_PTS).fit_predict(X), gal, abell)}
        print(s, {m: (by_squash[s][m]["n_clusters"], by_squash[s][m]["abell_recovered"]) for m in ("dbscan", "hdbscan")},
              flush=True)

    # 2. the methods, at the squash fixed in advance
    X = positions(gal["ra"], gal["dec"], gal["z"], los_squash=SQUASH)
    eps, _ = knee_eps(X)
    labels = {"HDBSCAN": HDBSCAN(min_cluster_size=MIN_PTS).fit_predict(X),
              "DBSCAN, eps at the 10-NN knee": DBSCAN(eps=eps, min_samples=MIN_PTS).fit_predict(X)}
    for name, e in TUNED_EPS.items():
        labels[name] = (DBSCAN(eps=e, min_samples=MIN_PTS).fit_predict(X) if name.startswith("DBSCAN")
                        else single_linkage(X, e))
    n_groups = len(set(labels["HDBSCAN"]) - {-1})
    labels["k-means"] = KMeans(n_groups, n_init=10, random_state=0).fit_predict(X)
    labels["Ward"] = fcluster(linkage(X, "ward"), t=n_groups, criterion="maxclust")
    ks = range(1, 41)
    gmm_fits = fit_path(X, ks, n_init=3, floor_scale=1e-4, max_iter=300)
    gmm_bic = {K: criteria(f["loglik"], K, 3, len(X))["bic"] for K, f in gmm_fits.items()}
    k_gmm = min(gmm_bic, key=gmm_bic.get)
    labels[f"Gaussian mixture (BIC, K={k_gmm})"] = predict_proba(X, gmm_fits[k_gmm]).argmax(axis=1)
    methods = {name: summary(lab, gal, abell) for name, lab in labels.items()}
    for name, m in methods.items():
        print(f"{name:44s} groups={m['n_clusters']:4d} noise={m['noise_share']:.2f} "
              f"abell={m['abell_recovered']}/{m['abell_total']} chance={m['chance_recovered']:.2f}", flush=True)

    # 3. control on a volume-limited sample: the same galaxies are visible at every redshift
    bright = (gal["M_r"] < M_R_LIMIT).to_numpy()
    Xb = X[bright]
    volume_limited = summary(HDBSCAN(min_cluster_size=MIN_PTS).fit_predict(Xb), gal[bright].reset_index(drop=True), abell)
    volume_limited["n_galaxies"] = int(bright.sum())
    print("volume-limited HDBSCAN", volume_limited, flush=True)

    np.save(ROOT / "results" / "c_hdbscan_labels.npy", labels["HDBSCAN"])
    np.savez_compressed(ROOT / "results" / "c_labels.npz", **{k.replace(" ", "_"): v for k, v in labels.items()})
    out = {"n_galaxies": len(gal), "z_range": [Z_MIN, Z_MAX], "abell": abell.to_dict("records"),
           "by_squash": by_squash, "squash_chosen": SQUASH, "eps_chosen": eps, "methods": methods,
           "gmm_bic": gmm_bic, "k_gmm": k_gmm, "volume_limited": volume_limited, "m_r_limit": M_R_LIMIT}
    (ROOT / "results" / "c_3d.json").write_text(json.dumps(out, indent=2, default=float))


if __name__ == "__main__":
    main()
