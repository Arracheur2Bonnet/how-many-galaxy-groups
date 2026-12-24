"""Part D: groups in colour. Red and blue galaxies as a Gaussian mixture, and where the red ones live.

Needs results/c_hdbscan_labels.npy from part C. Writes results/d_colours.json and figures/d_*.pdf.
"""
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Ellipse

from galaxies.em import criteria, fit_path, mixture_logpdf, predict_proba
from galaxies.sky import main_sample

ROOT = Path(__file__).resolve().parents[1]
STRATEVA_CUT = 2.22  # u - r separating early and late types in Strateva et al. (2001)
KS = range(1, 7)
Z_EDGES = [0.02, 0.04, 0.06, 0.08, 0.11, 0.13]


def colour_sample(z_min, z_max):
    gal = main_sample(z_min, z_max)
    # a handful of galaxies have a failed u magnitude; they are not part of either population
    return gal[gal["u_r"].between(0.5, 4.0)].reset_index(drop=True)


def red_component(model, colour_axis):
    return int(np.argmax(model["means"][:, colour_axis]))


def main():
    gal = colour_sample(0.02, 0.13)
    u_r = gal["u_r"].to_numpy()

    # 1. how many colour groups? (1-D)
    fits_1d = fit_path(u_r, KS, n_init=10, floor_scale=1e-3)
    crit_1d = {K: criteria(f["loglik"], K, 1, len(u_r)) for K, f in fits_1d.items()}
    best_1d = {name: min(KS, key=lambda K: crit_1d[K][name]) for name in ("aic", "bic")}
    two = fits_1d[2]
    grid = np.linspace(0.5, 4.0, 3501)
    post_red = predict_proba(grid, two)[:, red_component(two, 0)]
    # the wide blue component wins again far in the red tail: the boundary that matters is the
    # crossing between the two means
    lo, hi = np.sort(two["means"].ravel())
    between = (grid > lo) & (grid < hi)
    boundary = float(grid[between][np.argmin(np.abs(post_red[between] - 0.5))])

    # 2. colour and luminosity together (2-D): the red sequence is tilted
    X2 = gal[["M_r", "u_r"]].to_numpy()
    fits_2d = fit_path(X2, KS, n_init=10, floor_scale=1e-3)
    crit_2d = {K: criteria(f["loglik"], K, 2, len(X2)) for K, f in fits_2d.items()}
    best_2d = {name: min(KS, key=lambda K: crit_2d[K][name]) for name in ("aic", "bic")}
    two_2d = fits_2d[2]
    red_2d = red_component(two_2d, 1)
    cov = two_2d["covs"][red_2d]
    red_sequence_slope = float(cov[0, 1] / cov[0, 0])  # d(u-r)/dM_r inside the red component

    # no K-correction is applied, so the observed colours redden with redshift: the boundary in slices of
    # redshift, and the slope of the red sequence at fixed redshift
    by_z = []
    # the flux limit keeps only luminous, redder galaxies far away: the slices are fitted again on galaxies
    # luminous enough to be seen in every slice
    luminous = gal["M_r"].between(-23, -21.2)
    for z_lo, z_hi, keep, name in [(a, b, k, n) for k, n in ((gal["M_r"] < 0, "all"), (luminous, "luminous"))
                                   for a, b in zip(Z_EDGES[:-1], Z_EDGES[1:])]:
        c = gal.loc[gal["z"].between(z_lo, z_hi) & keep, "u_r"].to_numpy()
        fit = fit_path(c, range(1, 3), n_init=10, floor_scale=1e-3)[2]
        a, b = np.sort(fit["means"].ravel())
        g = np.linspace(a, b, 2001)
        p = predict_proba(g, fit)[:, red_component(fit, 0)]
        rng = np.random.default_rng(0)
        boot = []
        for _ in range(50):
            f = fit_path(rng.choice(c, int(0.8 * len(c)), replace=False), range(1, 3), n_init=3, floor_scale=1e-3)[2]
            h = np.linspace(*np.sort(f["means"].ravel()), 2001)
            boot.append(h[np.argmin(np.abs(predict_proba(h, f)[:, red_component(f, 0)] - 0.5))])
        by_z.append({"sample": name, "range_80pct_subsamples": np.percentile(boot, [10, 90]).tolist(),
                     "z": [z_lo, z_hi], "n": len(c),
                     "boundary": float(g[np.argmin(np.abs(p - 0.5))]), "red_mean": float(b)})
    red_weight = np.sqrt(predict_proba(X2, two_2d)[:, red_2d])
    A = np.column_stack([np.ones(len(gal)), gal["M_r"], gal["z"]])
    slope_fixed_z = float(np.linalg.lstsq(A * red_weight[:, None], u_r * red_weight, rcond=None)[0][1])
    print("boundary by redshift", by_z, "slope at fixed z", slope_fixed_z)

    # 3. environment: red share inside the groups of part C and outside, at the same luminosity
    shell = colour_sample(0.05, 0.10)
    labels = np.load(ROOT / "results" / "c_hdbscan_labels.npy")
    shell_all = main_sample(0.05, 0.10)
    keep = shell_all["u_r"].between(0.5, 4.0).to_numpy()
    labels = labels[keep]
    assert len(labels) == len(shell)
    is_red = predict_proba(shell[["M_r", "u_r"]].to_numpy(), two_2d)[:, red_2d] > 0.5
    above_cut = shell["u_r"].to_numpy() > STRATEVA_CUT
    in_group = labels >= 0
    mag_bins = np.arange(-23.0, -19.4, 0.5)
    env = {"red_share_in_groups": float(is_red[in_group].mean()), "red_share_outside": float(is_red[~in_group].mean()),
           "n_in_groups": int(in_group.sum()), "n_outside": int((~in_group).sum()), "by_magnitude": []}
    for lo, hi in zip(mag_bins[:-1], mag_bins[1:]):
        sel = shell["M_r"].between(lo, hi).to_numpy()
        row = {"M_r": [float(lo), float(hi)]}
        # the same gap with a fixed colour cut instead of the mixture
        a, b = (above_cut[sel & in_group], above_cut[sel & ~in_group])
        row["gap_fixed_cut"] = float(a.mean() - b.mean())
        row["gap_fixed_cut_se"] = float(np.sqrt(a.mean() * (1 - a.mean()) / len(a)
                                                + b.mean() * (1 - b.mean()) / len(b)))
        for name, mask in (("groups", sel & in_group), ("outside", sel & ~in_group)):
            p, n = is_red[mask].mean() if mask.any() else np.nan, int(mask.sum())
            row[name] = {"red_share": float(p), "n": n, "se": float(np.sqrt(p * (1 - p) / n)) if n else np.nan}
        # the gap again, but only between galaxies of the same slice of redshift (0.01 wide)
        z_cell = (shell["z"].to_numpy() / 0.01).astype(int)
        cells = [(sel & in_group & (z_cell == c), sel & ~in_group & (z_cell == c)) for c in np.unique(z_cell)]
        cells = [(a, b, 1 / (1 / a.sum() + 1 / b.sum())) for a, b in cells if a.any() and b.any()]
        row["gap_fixed_z"] = float(np.average([is_red[a].mean() - is_red[b].mean() for a, b, _ in cells],
                                              weights=[w for *_, w in cells]))
        env["by_magnitude"].append(row)

    out = {"n": len(gal), "criteria_1d": crit_1d, "best_1d": best_1d, "boundary_two_components": boundary,
           "strateva_cut": STRATEVA_CUT,
           "two_components_1d": {"weights": two["weights"].tolist(), "means": two["means"].ravel().tolist(),
                                 "sds": np.sqrt(two["covs"].ravel()).tolist()},
           "criteria_2d": crit_2d, "best_2d": best_2d, "red_sequence_slope": red_sequence_slope,
           "red_sequence_slope_fixed_z": slope_fixed_z, "boundary_by_redshift": by_z,
           "red_share_whole_sample": float((predict_proba(X2, two_2d)[:, red_2d] > 0.5).mean()), "environment": env}
    (ROOT / "results" / "d_colours.json").write_text(json.dumps(out, indent=2))
    print(json.dumps({k: out[k] for k in ("best_1d", "boundary_two_components", "best_2d", "red_sequence_slope",
                                          "red_share_whole_sample")}, indent=1))
    print(json.dumps(env, indent=1))

    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8))
    axes[0].hist(u_r, bins=100, density=True, color="0.8")
    axes[0].plot(grid, np.exp(mixture_logpdf(grid, two)), "k", label="K = 2")
    if best_1d["bic"] != 2:
        axes[0].plot(grid, np.exp(mixture_logpdf(grid, fits_1d[best_1d["bic"]])), "--",
                     label=f"K = {best_1d['bic']} (BIC)")
    axes[0].axvline(boundary, color="tab:red", label=f"equal posterior, {boundary:.2f}")
    axes[0].axvline(STRATEVA_CUT, color="tab:blue", ls=":", label=f"Strateva cut, {STRATEVA_CUT}")
    axes[0].set(xlabel="$u-r$", ylabel="density", title="Two colour populations")
    axes[0].legend(fontsize=7)
    axes[1].scatter(X2[:, 0], X2[:, 1], s=0.3, alpha=0.2, color="k")
    for k in range(2):
        color = "tab:red" if k == red_2d else "tab:blue"
        vals, vecs = np.linalg.eigh(two_2d["covs"][k])
        angle = np.degrees(np.arctan2(vecs[1, 1], vecs[0, 1]))
        for n_sd in (1, 2):
            axes[1].add_patch(Ellipse(two_2d["means"][k], *(2 * n_sd * np.sqrt(vals[::-1])), angle=angle,
                                      fill=False, color=color, lw=1))
    axes[1].set(xlim=(-18, -23.5), ylim=(0.5, 4.0), xlabel="$M_r$", ylabel="$u-r$", title="2-D mixture, K = 2")
    centres = [np.mean(r["M_r"]) for r in env["by_magnitude"]]
    for name, color in (("groups", "tab:red"), ("outside", "tab:blue")):
        p = [r[name]["red_share"] for r in env["by_magnitude"]]
        se = [r[name]["se"] for r in env["by_magnitude"]]
        axes[2].errorbar(centres, p, yerr=se, marker="o", color=color, label=f"{name} of part C", capsize=2)
    axes[2].set(xlim=(-19.5, -23), xlabel="$M_r$", ylabel="share of red galaxies", title="Red share and environment")
    axes[2].legend()
    fig.tight_layout()
    fig.savefig(ROOT / "figures" / "d_colours.pdf")
    fig.savefig(ROOT / "figures" / "d_colours.png", dpi=150)


if __name__ == "__main__":
    main()
