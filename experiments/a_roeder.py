"""Part A: how many Gaussian components in the 82 velocities of Roeder (1990)?

Writes results/a_roeder.json and figures/a_*.pdf.
"""
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from sklearn.cluster import KMeans
from sklearn.model_selection import KFold

from galaxies.em import criteria, fit_gmm, mixture_logpdf

ROOT = Path(__file__).resolve().parents[1]
KS = range(1, 9)
N_INIT = 50


def cv_loglik(x, K, n_splits=10, repeats=5):
    """Mean held-out log-likelihood per point (higher is better)."""
    scores = []
    for rep in range(repeats):
        for train, test in KFold(n_splits, shuffle=True, random_state=rep).split(x):
            model = fit_gmm(x[train], K, n_init=10, seed=rep)
            scores.append(mixture_logpdf(x[test], model).mean())
    return float(np.mean(scores)), float(np.std(scores) / np.sqrt(len(scores)))


def bootstrap_choice(x, n_boot=200, seed=0):
    """K chosen by each criterion on bootstrap resamples: how stable is the answer?"""
    rng = np.random.default_rng(seed)
    chosen = {"aic": [], "aicc": [], "bic": []}
    for b in range(n_boot):
        xb = rng.choice(x, size=len(x), replace=True)
        crit = {K: criteria(fit_gmm(xb, K, n_init=10, seed=b)["loglik"], K, 1, len(x)) for K in KS}
        for name in chosen:
            chosen[name].append(min(KS, key=lambda K: crit[K][name]))
    return {name: np.bincount(v, minlength=max(KS) + 1)[1:].tolist() for name, v in chosen.items()}


def main():
    x = np.loadtxt(ROOT / "data" / "roeder_galaxies.csv", skiprows=1) / 1000  # 1000 km/s
    fits = {K: fit_gmm(x, K, n_init=N_INIT) for K in KS}
    table = {}
    for K, m in fits.items():
        cv_mean, cv_se = cv_loglik(x, K)
        table[K] = {"loglik": m["loglik"], **criteria(m["loglik"], K, 1, len(x)), "cv_loglik": cv_mean,
                    "cv_se": cv_se, "inertia_kmeans": KMeans(K, n_init=20, random_state=0).fit(x[:, None]).inertia_,
                    "distinct_local_optima": int(len(np.unique(np.round(m["all_logliks"], 3))))}
    best = {name: min(KS, key=lambda K: table[K][name]) for name in ("aic", "aicc", "bic")}
    best["cv"] = max(KS, key=lambda K: table[K]["cv_loglik"])
    boot = bootstrap_choice(x)

    out = {"n": len(x), "table": table, "best": best, "bootstrap_counts_K1_to_K8": boot,
           "components": {K: {"weights": fits[K]["weights"].tolist(), "means": fits[K]["means"].ravel().tolist(),
                              "sds": np.sqrt(fits[K]["covs"].ravel()).tolist()} for K in KS}}
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results" / "a_roeder.json").write_text(json.dumps(out, indent=2))

    figs = ROOT / "figures"
    figs.mkdir(exist_ok=True)
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.4))
    grid = np.linspace(5, 38, 1000)
    axes[0].hist(x, bins=30, density=True, color="0.8", edgecolor="white")
    for K, style in zip(sorted(set(best.values())), ["-", "--", ":", "-."]):
        axes[0].plot(grid, np.exp(mixture_logpdf(grid, fits[K])), style, label=f"K = {K}")
    axes[0].set(xlabel="velocity (1000 km/s)", ylabel="density", title="Fitted mixtures")
    axes[0].legend()
    ks = list(KS)
    for name in ("aic", "aicc", "bic"):
        axes[1].plot(ks, [table[K][name] for K in ks], marker="o", label=name.upper())
    axes[1].set(xlabel="K", ylabel="criterion (lower is better)", title="Information criteria")
    axes[1].legend()
    width = 0.27
    for i, name in enumerate(("aic", "aicc", "bic")):
        axes[2].bar(np.array(ks) + (i - 1) * width, boot[name], width, label=name.upper())
    axes[2].set(xlabel="K chosen", ylabel="bootstrap resamples (of 200)", title="Stability of the choice")
    axes[2].legend()
    fig.tight_layout()
    fig.savefig(figs / "a_roeder.pdf")
    fig.savefig(figs / "a_roeder.png", dpi=150)
    print(json.dumps({"best": best, "bootstrap": boot}, indent=1))
    for K in ks:
        t = table[K]
        print(f"K={K} loglik={t['loglik']:.2f} AIC={t['aic']:.1f} AICc={t['aicc']:.1f} BIC={t['bic']:.1f} "
              f"CV={t['cv_loglik']:.3f}±{t['cv_se']:.3f} optima={t['distinct_local_optima']}")


if __name__ == "__main__":
    main()
