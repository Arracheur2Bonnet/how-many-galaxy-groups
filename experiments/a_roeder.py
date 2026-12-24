"""Part A: how many Gaussian components in the 82 velocities of Roeder (1990)?

Writes results/a_roeder.json and figures/a_roeder.pdf.
"""
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from sklearn.cluster import KMeans
from sklearn.model_selection import KFold

from galaxies.em import criteria, fit_gmm, fit_path, mixture_logpdf

ROOT = Path(__file__).resolve().parents[1]
KS = range(1, 9)
N_INIT = 50
WORKERS = 6
# Variance floor relative to the variance of the data: no component narrower than about
# 3 % of the overall standard deviation (here ~140 km/s). The weak guard is kept to show
# what happens when components are free to sit on two or three galaxies.
FLOOR = 1e-3
WEAK_FLOOR = 1e-6
FLOORS = [1e-6, 1e-5, 1e-4, 3e-4, 1e-3, 3e-3, 1e-2]
NAMES = ("aic", "aicc", "bic")


def heldout_score(args):
    x, train, test, K, seed = args
    return mixture_logpdf(x[test], fit_gmm(x[train], K, n_init=10, seed=seed, floor_scale=FLOOR))


def cv_loglik(x, K, pool, n_splits=10, repeats=20, first_seed=0):
    """Held-out log-likelihood of every galaxy (higher is better), averaged over the repeats: repeating the
    folds gives no new galaxies, so the standard errors must be computed over the 82 galaxies, not over the folds."""
    jobs = [(x, train, test, K, first_seed + rep) for rep in range(repeats)
            for train, test in KFold(n_splits, shuffle=True, random_state=first_seed + rep).split(x)]
    scores = np.zeros((repeats, len(x)))
    for (_, _, test, _, rep), s in zip(jobs, pool.map(heldout_score, jobs)):
        scores[rep - first_seed, test] = s
    return scores.mean(axis=0)


def choice_on_subsample(args):
    xs, seed = args
    fits = fit_path(xs, KS, n_init=10, seed=seed, floor_scale=FLOOR)
    crit = {K: criteria(fits[K]["loglik"], K, 1, len(xs)) for K in KS}
    return {name: min(KS, key=lambda K: crit[K][name]) for name in NAMES}


def subsample_choice(x, pool, n_rep=200, frac=0.8, seed=0):
    """K chosen on random 80 % subsamples. Without replacement on purpose: the duplicates of a
    bootstrap resample are points a component can collapse onto."""
    rng = np.random.default_rng(seed)
    jobs = [(rng.choice(x, size=int(frac * len(x)), replace=False), b) for b in range(n_rep)]
    picks = list(pool.map(choice_on_subsample, jobs))
    return {name: np.bincount([p[name] for p in picks], minlength=max(KS) + 1)[1:].tolist() for name in NAMES}


def main():
    x = np.loadtxt(ROOT / "data" / "roeder_galaxies.csv", skiprows=1) / 1000  # 1000 km/s
    fits = fit_path(x, KS, n_init=N_INIT, floor_scale=FLOOR)
    weak = fit_path(x, KS, n_init=N_INIT, floor_scale=WEAK_FLOOR)
    pool = ProcessPoolExecutor(WORKERS)
    table = {}
    cv = {K: cv_loglik(x, K, pool) for K in KS}
    best_cv = max(KS, key=lambda K: cv[K].mean())
    for K, m in fits.items():
        loss = cv[best_cv] - cv[K]  # paired: the same galaxies under the best K and under this one
        table[K] = {"loglik": m["loglik"], **criteria(m["loglik"], K, 1, len(x)), "cv_loglik": float(cv[K].mean()),
                    "cv_loss": float(loss.mean()), "cv_loss_se": float(loss.std(ddof=1) / np.sqrt(len(x))),
                    "min_sd": float(np.sqrt(m["covs"].min())),
                    "distinct_local_optima": int(len(np.unique(np.round(m["all_logliks"], 3)))),
                    "loglik_weak_guard": weak[K]["loglik"], "min_sd_weak_guard": float(np.sqrt(weak[K]["covs"].min())),
                    "inertia_kmeans": float(KMeans(K, n_init=20, random_state=0).fit(x[:, None]).inertia_)}
    best = {name: min(KS, key=lambda K: table[K][name]) for name in NAMES}
    best["cv"] = best_cv
    # one-standard-error rule on the paired differences: the smallest K that loses less than one SE
    best["cv_1se"] = min(K for K in KS if table[K]["cv_loss"] <= table[K]["cv_loss_se"])
    # does the choice depend on the number of folds (82 folds: leave-one-out) and on the random folds?
    by_folds = {}
    for n_splits, repeats, first in ((5, 20, 0), (10, 20, 0), (20, 20, 0), (82, 1, 0),
                                     (10, 20, 100), (10, 20, 200), (20, 20, 100), (20, 20, 200)):
        score = {K: cv_loglik(x, K, pool, n_splits, repeats, first) for K in KS}
        top = max(KS, key=lambda K: score[K].mean())
        loss = {K: score[top] - score[K] for K in KS}
        se = {K: float(loss[K].std(ddof=1) / np.sqrt(len(x))) for K in KS}
        one_se = min(K for K in KS if loss[K].mean() <= se[K])
        by_folds[f"{n_splits}" if first == 0 else f"{n_splits}, folds {first}"] = {
            "best": top, "one_se": one_se, "loss": {K: float(loss[K].mean()) for K in KS}, "loss_se": se}
        print(n_splits, "folds, seed", first, ": best", top, "one-SE", one_se, flush=True)
    # and on the variance floor?
    by_floor = {}
    for scale in FLOORS:
        path = fit_path(x, KS, n_init=N_INIT, floor_scale=scale)
        bic = {K: criteria(path[K]["loglik"], K, 1, len(x))["bic"] for K in KS}
        by_floor[scale] = {"min_sd_kms": float(1000 * np.sqrt(scale * x.var(ddof=1))), "bic": bic,
                           "best": min(bic, key=bic.get)}
    print("BIC by floor", {f: v["best"] for f, v in by_floor.items()}, flush=True)
    weak_crit = {K: criteria(weak[K]["loglik"], K, 1, len(x)) for K in KS}
    best_weak = {name: min(KS, key=lambda K: weak_crit[K][name]) for name in NAMES}
    stability = subsample_choice(x, pool)
    pool.shutdown()

    out = {"n": len(x), "floor_scale": FLOOR, "table": table, "best": best,
           "cv_by_folds": by_folds, "bic_by_floor": by_floor, "best_with_weak_guard": best_weak,
           "subsample_counts_K1_to_K8": stability,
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
    for name in NAMES:
        axes[1].plot(ks, [table[K][name] for K in ks], marker="o", label=name.upper())
    axes[1].set(xlabel="K", ylabel="criterion (lower is better)", title="Information criteria")
    axes[1].legend()
    width = 0.27
    for i, name in enumerate(NAMES):
        axes[2].bar(np.array(ks) + (i - 1) * width, stability[name], width, label=name.upper())
    axes[2].set(xlabel="K chosen", ylabel="subsamples (of 200)", title="Choice on 80 % subsamples")
    axes[2].legend()
    fig.tight_layout()
    fig.savefig(figs / "a_roeder.pdf")
    fig.savefig(figs / "a_roeder.png", dpi=150)
    print(json.dumps({"best": best, "best_with_weak_guard": best_weak, "subsamples": stability}, indent=1))
    for K in ks:
        t = table[K]
        print(f"K={K} loglik={t['loglik']:.2f} AIC={t['aic']:.1f} AICc={t['aicc']:.1f} BIC={t['bic']:.1f} "
              f"CV={t['cv_loglik']:.3f} loss={t['cv_loss']:.3f}+-{t['cv_loss_se']:.3f} min_sd={t['min_sd']:.3f} "
              f"weak: ll={t['loglik_weak_guard']:.2f} min_sd={t['min_sd_weak_guard']:.3f}")


if __name__ == "__main__":
    main()
