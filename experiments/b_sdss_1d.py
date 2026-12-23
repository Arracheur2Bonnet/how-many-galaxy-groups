"""Part B: the same question on the SDSS redshifts of the same sky window.

How does the number of components chosen by AIC and BIC change when the sample grows
from the 82 galaxies of Roeder to every SDSS main-sample galaxy of the window?
Writes results/b_sdss_1d.json and figures/b_*.pdf.
"""
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from galaxies.em import criteria, drop_start, fit_path, kmeanspp_start, mixture_logpdf, run_em, split_start

ROOT = Path(__file__).resolve().parents[1]
C_KMS = 299792.458
Z_MIN, Z_MAX = 0.02, 0.13  # covers the velocity range of Roeder's 82 galaxies (0.031 to 0.114)
SIZES = [82, 200, 500, 1000, 2000, 5000]
REPEATS = 20
K_MAX = 15
K_MAX_FULL = 30
SEEDS_FULL = [0, 1]  # two independent searches, to see whether the choice of K is stable
FLOOR = 1e-3  # same variance floor as part A
WORKERS = 10


def load_velocities():
    df = pd.read_csv(ROOT / "data" / "sdss_crb.csv")
    # main galaxy sample only (Petrosian r < 17.77): one selection rule for the whole range
    gal = df[(df["class"] == "GALAXY") & (df["petroMag_r"] < 17.77) & df["z"].between(Z_MIN, Z_MAX)]
    return gal["z"].to_numpy() * C_KMS / 1000  # 1000 km/s, the unit of part A


def path_criteria(args):
    x, k_max, n_init, seed = args
    fits = fit_path(x, range(1, k_max + 1), n_init=n_init, seed=seed, floor_scale=FLOOR, max_iter=500)
    return {K: {"loglik": f["loglik"], **criteria(f["loglik"], K, 1, len(x))} for K, f in fits.items()}


def em_run(args):
    v, start, floor, max_iter = args
    fit = run_em(v[:, None], *start, floor, max_iter)
    del fit["history"]
    return fit


def full_path(v, pool, seed, floor_scale=FLOOR, k_max=K_MAX_FULL):
    """Best fit for every K on the full sample. BIC separates neighbouring K by a few units, less than the gap
    between two local maxima, so the search goes up in K (k-means++ starts, every component of the K-1 fit split),
    down (every component of the K+1 fit removed), then up again."""
    X, floor = v[:, None], floor_scale * np.var(v, ddof=1)
    rng = np.random.default_rng(seed)
    fits = {}

    def improve(K, starts):
        # short runs from every start, then only the five best go on to convergence
        short = sorted(pool.map(em_run, [(v, s, floor, 100) for s in starts]), key=lambda f: -f["loglik"])[:5]
        runs = list(pool.map(em_run, [(v, (f["weights"], f["means"], f["covs"]), floor, 2000) for f in short]))
        fits[K] = max(runs + ([fits[K]] if K in fits else []), key=lambda f: f["loglik"])

    def splits(K):
        return [split_start(fits[K - 1], spread, k) for k in range(K - 1) for spread in (0.5, 0.05)]

    for K in range(1, k_max + 1):
        improve(K, [kmeanspp_start(X, K, rng, floor) for _ in range(20)] + (splits(K) if K > 1 else []))
    for K in range(k_max - 1, 0, -1):
        improve(K, [drop_start(fits[K + 1], k) for k in range(K + 1)])
    for K in range(2, k_max + 1):
        improve(K, splits(K))
    return fits


def choice(args):
    crit = path_criteria(args)
    return {name: min(crit, key=lambda K: crit[K][name]) for name in ("aic", "bic")}


def main():
    v = load_velocities()
    rng = np.random.default_rng(0)
    pool = ProcessPoolExecutor(WORKERS)
    by_size = {}
    for n in SIZES:
        picks = list(pool.map(choice, [(rng.choice(v, n, replace=False), K_MAX, 3, seed) for seed in range(REPEATS)]))
        by_size[n] = {name: [p[name] for p in picks] for name in ("aic", "bic")}
        print(n, {name: (float(np.median(k)), min(k), max(k)) for name, k in by_size[n].items()}, flush=True)

    searches = []
    for seed in SEEDS_FULL:
        searches.append(full_path(v, pool, seed))
        crit = {K: criteria(f["loglik"], K, 1, len(v)) for K, f in searches[-1].items()}
        print("search", seed, {name: min(crit, key=lambda K: crit[K][name]) for name in ("aic", "bic")}, flush=True)
    pool.shutdown()
    full_fits = {K: max((s[K] for s in searches), key=lambda f: f["loglik"]) for K in searches[0]}
    crit_full = {K: {"loglik": f["loglik"], **criteria(f["loglik"], K, 1, len(v))} for K, f in full_fits.items()}
    best_full = {name: min(crit_full, key=lambda K: crit_full[K][name]) for name in ("aic", "bic")}
    by_size[len(v)] = {name: [best_full[name]] for name in ("aic", "bic")}
    print(len(v), best_full, flush=True)
    full = full_fits[best_full["bic"]]
    order = np.argsort(full["means"].ravel())
    comps = [{"weight": float(full["weights"][k]), "mean_1000kms": float(full["means"][k, 0]),
              "sd_1000kms": float(np.sqrt(full["covs"][k, 0, 0]))} for k in order]

    def components(fit):
        o = np.argsort(fit["means"].ravel())
        return [{"weight": float(fit["weights"][k]), "mean_1000kms": float(fit["means"][k, 0]),
                 "sd_1000kms": float(np.sqrt(fit["covs"][k, 0, 0]))} for k in o]

    out = {"n_full": len(v), "z_range": [Z_MIN, Z_MAX], "chosen_K_by_size": by_size,
           "criteria_full": {K: c for K, c in crit_full.items()}, "best_full": best_full, "bic_components": comps,
           "components_full": {K: components(f) for K, f in full_fits.items()},
           "loglik_by_search": [{K: f["loglik"] for K, f in s.items()} for s in searches]}
    (ROOT / "results" / "b_sdss_1d.json").write_text(json.dumps(out, indent=2))

    fig, axes = plt.subplots(1, 2, figsize=(11, 3.6))
    sizes = list(by_size)
    for name, color in (("aic", "tab:blue"), ("bic", "tab:orange")):
        med = [np.median(by_size[n][name]) for n in sizes]
        lo = [np.percentile(by_size[n][name], 10) for n in sizes]
        hi = [np.percentile(by_size[n][name], 90) for n in sizes]
        axes[0].plot(sizes, med, marker="o", color=color, label=name.upper())
        axes[0].fill_between(sizes, lo, hi, color=color, alpha=0.2)
    axes[0].set(xscale="log", xlabel="number of galaxies N", ylabel="K chosen",
                title="K chosen against sample size")
    axes[0].legend()
    grid = np.linspace(v.min(), v.max(), 2000)
    axes[1].hist(v, bins=150, density=True, color="0.8")
    axes[1].plot(grid, np.exp(mixture_logpdf(grid, full)), color="k", lw=1, label=f"mixture, K = {len(comps)}")
    for k in order:
        w, m, s = full["weights"][k], full["means"][k, 0], np.sqrt(full["covs"][k, 0, 0])
        axes[1].plot(grid, w * np.exp(-0.5 * ((grid - m) / s) ** 2) / (s * np.sqrt(2 * np.pi)), lw=0.7)
    axes[1].set(xlabel="velocity cz (1000 km/s)", ylabel="density", title=f"All {len(v)} SDSS galaxies, BIC choice")
    axes[1].legend()
    fig.tight_layout()
    fig.savefig(ROOT / "figures" / "b_sdss_1d.pdf")
    fig.savefig(ROOT / "figures" / "b_sdss_1d.png", dpi=150)


if __name__ == "__main__":
    main()
