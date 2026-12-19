"""Part C: where are the groups in 3-D? Density-based, hierarchical, partitional and mixture
clustering of the galaxies of the Corona Borealis supercluster, checked against the known Abell clusters.

Writes results/c_3d.json and figures/c_*.pdf.
"""
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage
from sklearn.cluster import DBSCAN, HDBSCAN, KMeans
from sklearn.neighbors import NearestNeighbors

from galaxies.em import criteria, fit_path, predict_proba
from galaxies.sky import DATA, main_sample, match_clusters, positions

ROOT = Path(__file__).resolve().parents[1]
Z_MIN, Z_MAX = 0.05, 0.10
SQUASHES = [1, 2, 4, 6, 8, 12]
MIN_PTS = 10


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
            "recovered_names": clusters["name"][recovered].tolist()}


def main():
    gal = main_sample(Z_MIN, Z_MAX)
    abell = pd.read_csv(DATA / "abell_crb.csv")
    abell = abell[abell["z"].between(Z_MIN + 0.005, Z_MAX - 0.005)].reset_index(drop=True)

    # 1. the distance: how much should the line of sight be squashed?
    by_squash = {}
    for s in SQUASHES:
        X = positions(gal["ra"], gal["dec"], gal["z"], los_squash=s)
        eps, _ = knee_eps(X)
        by_squash[s] = {"eps": eps,
                        "dbscan": summary(DBSCAN(eps=eps, min_samples=MIN_PTS).fit_predict(X), gal, abell),
                        "hdbscan": summary(HDBSCAN(min_cluster_size=MIN_PTS).fit_predict(X), gal, abell)}
        print(s, {m: (by_squash[s][m]["n_clusters"], by_squash[s][m]["abell_recovered"]) for m in ("dbscan", "hdbscan")},
              flush=True)
    s_best = max(SQUASHES, key=lambda s: (by_squash[s]["hdbscan"]["abell_recovered"], -s))

    # 2. the methods, at that distance
    X = positions(gal["ra"], gal["dec"], gal["z"], los_squash=s_best)
    eps, kdist = knee_eps(X)
    labels = {"DBSCAN": DBSCAN(eps=eps, min_samples=MIN_PTS).fit_predict(X),
              "HDBSCAN": HDBSCAN(min_cluster_size=MIN_PTS).fit_predict(X)}
    n_groups = len(set(labels["HDBSCAN"]) - {-1})
    labels["k-means"] = KMeans(n_groups, n_init=10, random_state=0).fit_predict(X)
    # single linkage cut at the linking length eps is the astronomers' friends-of-friends;
    # groups smaller than MIN_PTS are called noise so that it compares with DBSCAN
    fof = fcluster(linkage(X, "single"), t=eps, criterion="distance")
    counts = np.bincount(fof)
    labels["single linkage (FoF)"] = np.where(counts[fof] >= MIN_PTS, fof, -1)
    labels["Ward"] = fcluster(linkage(X, "ward"), t=n_groups, criterion="maxclust")
    ks = range(1, 41)
    gmm_fits = fit_path(X, ks, n_init=3, ridge_scale=1e-4, max_iter=300)
    gmm_bic = {K: criteria(f["loglik"], K, 3, len(X))["bic"] for K, f in gmm_fits.items()}
    k_gmm = min(gmm_bic, key=gmm_bic.get)
    labels[f"Gaussian mixture (BIC, K={k_gmm})"] = predict_proba(X, gmm_fits[k_gmm]).argmax(axis=1)
    methods = {name: summary(lab, gal, abell) for name, lab in labels.items()}
    for name, m in methods.items():
        print(f"{name:32s} clusters={m['n_clusters']:4d} noise={m['noise_share']:.2f} "
              f"abell={m['abell_recovered']}/{m['abell_total']} matching={m['found_matching_an_abell']}")

    np.save(ROOT / "results" / "c_hdbscan_labels.npy", labels["HDBSCAN"])
    out = {"n_galaxies": len(gal), "z_range": [Z_MIN, Z_MAX], "abell": abell.to_dict("records"),
           "by_squash": by_squash, "squash_chosen": s_best, "eps_chosen": eps, "methods": methods,
           "gmm_bic": gmm_bic, "k_gmm": k_gmm}
    (ROOT / "results" / "c_3d.json").write_text(json.dumps(out, indent=2, default=float))

    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    raw = positions(gal["ra"], gal["dec"], gal["z"])
    axes[0].scatter(raw[:, 0], raw[:, 2], s=0.3, color="k")
    axes[0].set(xlabel="transverse (Mpc)", ylabel="line of sight (Mpc)", title="Redshift space: clusters are stretched")
    axes[1].plot(kdist)
    axes[1].axhline(eps, color="tab:red", ls="--", label=f"eps = {eps:.2f} Mpc")
    axes[1].set(xlabel="galaxies, sorted", ylabel=f"distance to {MIN_PTS}th neighbour (Mpc)",
                title=f"k-NN curve (squash = {s_best})")
    axes[1].legend()
    lab = labels["HDBSCAN"]
    axes[2].scatter(gal["ra"][lab == -1], gal["dec"][lab == -1], s=0.3, color="0.8")
    axes[2].scatter(gal["ra"][lab >= 0], gal["dec"][lab >= 0], s=1, c=lab[lab >= 0], cmap="tab20")
    axes[2].scatter(abell["ra"], abell["dec"], marker="x", color="k", s=40, label="Abell clusters")
    axes[2].invert_xaxis()
    axes[2].set(xlabel="RA (deg)", ylabel="Dec (deg)", title="HDBSCAN groups")
    axes[2].legend(loc="lower left", fontsize=8)
    fig.tight_layout()
    fig.savefig(ROOT / "figures" / "c_3d.pdf")
    fig.savefig(ROOT / "figures" / "c_3d.png", dpi=150)


if __name__ == "__main__":
    main()
