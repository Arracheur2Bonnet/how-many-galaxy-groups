"""The five figures of the report, at the width of the page, from the saved results of every part.

    python -m experiments.report_figures

Needs results/*.json, results/c_hdbscan_labels.npy and data/spectra.npz. Writes figures/fig1..fig5.pdf.
"""
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Ellipse
from scipy.stats import norm
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

from galaxies.em import fit_path, mixture_logpdf
from galaxies.sky import C_KMS, DATA, found_groups, is_near, main_sample, positions
from experiments import c_3d, d_colours, e_classify, h_nmf

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "figures"
WIDTH = 6.7  # inches: the text width of an A4 page with 2 cm margins
plt.rcParams.update({"font.size": 7.5, "axes.titlesize": 8, "axes.labelsize": 7.5, "legend.fontsize": 6.5,
                     "xtick.labelsize": 6.5, "ytick.labelsize": 6.5, "axes.spines.top": False,
                     "axes.spines.right": False, "savefig.bbox": "tight", "savefig.pad_inches": 0.02})


LABEL = {"aic": "AIC", "aicc": "AICc", "bic": "BIC"}
# label offsets (points) for the Abell clusters of figure 3c that sit close to each other
OFFSETS = {"A2061": ((4, -8), "left"), "A2065": ((4, -7), "left"), "A2067": ((0, 6), "center"),
           "A2092": ((-4, 4), "right"), "A2089": ((-4, 5), "right"), "A2056": ((4, 5), "left")}


def load(name):
    return json.loads((ROOT / "results" / f"{name}.json").read_text())


def mixture_1d(grid, comps):
    return sum(w * norm.pdf(grid, m, s) for w, m, s in zip(comps["weights"], comps["means"], comps["sds"]))


def save(fig, name):
    fig.savefig(FIG / f"{name}.pdf")
    fig.savefig(FIG / f"{name}.png", dpi=200)
    plt.close(fig)


def fig1_roeder():
    a = load("a_roeder")
    x = np.loadtxt(DATA / "roeder_galaxies.csv", skiprows=1) / 1000
    fig, axes = plt.subplots(1, 3, figsize=(WIDTH, 1.9))
    grid = np.linspace(7, 36, 800)
    axes[0].hist(x, bins=np.arange(7, 36.5, 0.75), density=True, color="0.82")
    for K, style, label in ((3, "-", "K = 3 (BIC, CV)"), (5, "--", "K = 5 (AICc)")):
        axes[0].plot(grid, mixture_1d(grid, a["components"][str(K)]), style, color="k", lw=0.9, label=label)
    axes[0].set(xlabel="velocity (1000 km/s)", ylabel="density", title="(a) The 82 galaxies", ylim=(0, 0.36))
    # headroom above the curves, so the legend sits on empty space
    axes[0].legend(frameon=False, loc="upper right", fontsize=6)
    ks = np.arange(1, 9)
    for name, marker in (("aic", "o"), ("aicc", "s"), ("bic", "^")):
        axes[1].plot(ks, [a["table"][str(k)][name] for k in ks], marker=marker, ms=3, lw=0.9, label=LABEL[name])
    axes[1].set(xlabel="K", ylabel="criterion (lower is better)", title="(b) Information criteria")
    axes[1].legend(frameon=False)
    width = 0.27
    for i, name in enumerate(("aic", "aicc", "bic")):
        axes[2].bar(ks + (i - 1) * width, a["subsample_counts_K1_to_K8"][name], width, label=LABEL[name])
    axes[2].set(xlabel="K chosen", ylabel="subsamples (of 200)", title="(c) Stability of the choice")
    axes[2].legend(frameon=False)
    fig.tight_layout(w_pad=1.0)
    save(fig, "fig1")


def fig2_sdss_1d():
    b = load("b_sdss_1d")
    abell = pd.read_csv(DATA / "abell_crb.csv")
    gal = main_sample(0.02, 0.13)
    v = gal["z"].to_numpy() * C_KMS / 1000
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 2.0), gridspec_kw={"width_ratios": [1, 1.9]})
    sizes = [int(n) for n in b["chosen_K_by_size"]]
    for name, color in (("aic", "tab:blue"), ("bic", "tab:orange")):
        ks = [b["chosen_K_by_size"][str(n)][name] for n in sizes]
        axes[0].plot(sizes, [np.median(k) for k in ks], marker="o", ms=3, color=color, label=LABEL[name])
        axes[0].fill_between(sizes, [np.percentile(k, 10) for k in ks], [np.percentile(k, 90) for k in ks],
                             color=color, alpha=0.2, lw=0)
    axes[0].axvline(82, color="0.5", ls=":", lw=0.8)
    axes[0].set_ylim(-2.5, None)
    axes[0].text(92, -2.0, "Roeder's N", fontsize=6, color="0.4")
    axes[0].set(xscale="log", xlabel="number of galaxies N", ylabel="K chosen", title="(a) K chosen against sample size")
    axes[0].legend(frameon=False, loc="upper left")
    grid = np.linspace(6, 39, 2000)
    axes[1].hist(v, bins=np.arange(6, 39.2, 0.2), density=True, color="0.82")
    k_bic, k_aic = b["best_full"]["bic"], b["best_full"]["aic"]
    comps_aic = b["components_full"][str(k_aic)]
    for c in comps_aic:
        axes[1].plot(grid, c["weight"] * norm.pdf(grid, c["mean_1000kms"], c["sd_1000kms"]), lw=0.5)
    for K, style, crit in ((k_aic, "-", "AIC"), (k_bic, "--", "BIC")):
        total = sum(c["weight"] * norm.pdf(grid, c["mean_1000kms"], c["sd_1000kms"]) for c in b["components_full"][str(K)])
        axes[1].plot(grid, total, style, color="k", lw=0.8, label=f"mixture, K = {K} ({crit})")
    near = abell[abell["z"].between(0.02, 0.13)]
    axes[1].plot(near["z"] * C_KMS / 1000, np.full(len(near), 0.117), "v", color="tab:red", ms=3,
                 label="Abell clusters")
    axes[1].set(xlabel="velocity cz (1000 km/s)", ylabel="density", ylim=(0, 0.125),
                title=f"(b) All {len(v):,} SDSS main-sample galaxies of the window")
    axes[1].legend(frameon=False, loc="upper left", fontsize=6, bbox_to_anchor=(0, 0.9))
    fig.tight_layout(w_pad=1.0)
    save(fig, "fig2")


def fig3_space():
    c, sweep = load("c_3d"), load("c_eps_sweep")
    gal = main_sample(c_3d.Z_MIN, c_3d.Z_MAX)
    abell = pd.DataFrame(c["abell"])
    labels = np.load(ROOT / "results" / "c_hdbscan_labels.npy")
    fig, axes = plt.subplots(1, 3, figsize=(WIDTH, 2.15), gridspec_kw={"width_ratios": [1, 1.1, 1.2]})
    strip = gal["dec"].between(27.2, 28.4).to_numpy()  # a thin strip through Abell 2065 and 2089
    raw = positions(gal["ra"][strip], gal["dec"][strip], gal["z"][strip])
    axes[0].scatter(raw[:, 0], raw[:, 2], s=0.4, color="k", lw=0)
    axes[0].set(xlabel="transverse (Mpc)", ylabel="line of sight (Mpc)", title="(a) A strip in redshift space")
    eps = sorted(float(e) for e in sweep["sweep"])
    for name, key, color in (("DBSCAN", "dbscan", "tab:blue"), ("single linkage (FoF)", "single_linkage", "tab:green")):
        axes[1].plot(eps, [sweep["sweep"][f"{e:g}" if f"{e:g}" in sweep["sweep"] else str(e)][key]["abell_recovered"]
                           for e in eps], marker="o", ms=3, color=color, label=name)
    axes[1].axhline(c["methods"]["HDBSCAN"]["abell_recovered"], color="tab:red", ls="--", lw=0.9,
                    label="HDBSCAN (no $\\varepsilon$)")
    axes[1].axvline(c["eps_chosen"], color="0.5", ls=":", lw=0.8)
    axes[1].text(c["eps_chosen"] - 0.14, 2.6, "10-NN knee", fontsize=6, color="0.4", rotation=90, ha="right", va="center")
    axes[1].set(xlabel="$\\varepsilon$ (Mpc)", ylabel="Abell recovered (of 10)", ylim=(-0.4, 10.4),
                title=f"(b) Recovery against $\\varepsilon$ (squash {c['squash_chosen']})")
    axes[1].legend(frameon=False, loc="center right")
    axes[2].scatter(gal["ra"][labels == -1], gal["dec"][labels == -1], s=0.3, color="0.88", lw=0)
    axes[2].scatter(gal["ra"][labels >= 0], gal["dec"][labels >= 0], s=0.5, color="0.55", lw=0)
    # only the groups that sit on an Abell cluster are coloured, with the name of the cluster
    found = found_groups(labels, gal)
    # tab10 without its grey, which would look like an unmatched group, plus navy
    colours = [plt.cm.tab10(k) for k in range(10) if k != 7] + ["navy"]
    for i, cl in abell.iterrows():
        for label, (ra, dec, z, _) in found.items():
            if is_near(ra, dec, z, cl["ra"], cl["dec"], cl["z"]):
                axes[2].scatter(gal["ra"][labels == label], gal["dec"][labels == label], s=1.2, color=colours[i % 10], lw=0)
        short = cl["name"].replace("Abell ", "A")
        offset, ha = OFFSETS.get(short, ((4, 3), "left"))
        axes[2].annotate(short, (cl["ra"], cl["dec"]), xytext=offset, textcoords="offset points", fontsize=5, ha=ha)
    axes[2].scatter(abell["ra"], abell["dec"], marker="x", color="k", s=18, lw=0.8, label="Abell clusters")
    axes[2].invert_xaxis()
    axes[2].set(xlabel="RA (deg)", ylabel="Dec (deg)", title="(c) HDBSCAN groups, 0.05 < z < 0.10")
    axes[2].legend(loc="lower left", framealpha=0.9, edgecolor="none")
    fig.tight_layout(w_pad=0.8)
    save(fig, "fig3")


def fig4_colour():
    d = load("d_colours")
    gal = d_colours.colour_sample(0.02, 0.13)
    X2 = gal[["M_r", "u_r"]].to_numpy()
    two_2d = fit_path(X2, range(1, 3), n_init=10, floor_scale=1e-3)[2]
    red = int(np.argmax(two_2d["means"][:, 1]))
    fig, axes = plt.subplots(1, 3, figsize=(WIDTH, 2.0))
    grid = np.linspace(0.5, 4.0, 800)
    axes[0].hist(gal["u_r"], bins=90, density=True, color="0.82")
    comps = d["two_components_1d"]
    for k in range(2):
        axes[0].plot(grid, comps["weights"][k] * norm.pdf(grid, comps["means"][k], comps["sds"][k]),
                     color="tab:red" if comps["means"][k] > 2.5 else "tab:blue", lw=0.9)
    axes[0].axvline(d["boundary_two_components"], ymax=0.7, color="k", lw=0.8,
                    label=f"equal posterior ({d['boundary_two_components']:.2f})")
    axes[0].axvline(d["strateva_cut"], ymax=0.7, color="k", ls=":", lw=0.8, label=f"Strateva et al. cut ({d['strateva_cut']})")
    axes[0].set(xlabel="colour $u-r$", ylabel="density", title="(a) Colour, two-component mixture", ylim=(0, 1.75))
    axes[0].legend(frameon=False, loc="upper left")
    axes[1].scatter(X2[:, 0], X2[:, 1], s=0.2, alpha=0.25, color="k", lw=0)
    for k in range(2):
        vals, vecs = np.linalg.eigh(two_2d["covs"][k])
        angle = np.degrees(np.arctan2(vecs[1, 1], vecs[0, 1]))
        for n_sd in (1, 2):
            axes[1].add_patch(Ellipse(two_2d["means"][k], *(2 * n_sd * np.sqrt(vals[::-1])), angle=angle, fill=False,
                                      color="tab:red" if k == red else "tab:blue", lw=0.9))
    axes[1].set(xlim=(-18.3, -23.3), ylim=(0.8, 3.6), xlabel="absolute magnitude $M_r$", ylabel="$u-r$",
                title="(b) Colour against absolute magnitude")
    rows = d["environment"]["by_magnitude"]
    centres = [np.mean(r["M_r"]) for r in rows]
    for name, color, label in (("groups", "tab:red", "in an HDBSCAN group"), ("outside", "tab:blue", "outside groups")):
        axes[2].errorbar(centres, [r[name]["red_share"] for r in rows], yerr=[r[name]["se"] for r in rows],
                         marker="o", ms=3, lw=0.9, capsize=1.5, color=color, label=label)
    axes[2].set(xlim=(-19.5, -23.2), xlabel="absolute magnitude $M_r$", ylabel="share of red galaxies",
                title="(c) Share of red galaxies")
    axes[2].legend(frameon=False)
    fig.tight_layout(w_pad=1.0)
    save(fig, "fig4")


def fig5_spectra_and_labels():
    h = load("h_nmf")
    factors = np.load(ROOT / "results" / "h_nmf_factors.npz")
    W, H, wave, ids = factors["W"], factors["H"], factors["wavelength"], factors["specobjid"]
    share = W / W.sum(axis=1, keepdims=True)
    gal = main_sample(0.02, 0.13).set_index("specobjid")
    u_r = gal.loc[ids, "u_r"].to_numpy()
    blue = h["template_bluest"]
    fig, axes = plt.subplots(1, 3, figsize=(WIDTH, 2.1), gridspec_kw={"width_ratios": [2.0, 1, 1.1]})
    offset = 2.6
    red = int(np.argmax(H[:, wave > 7500].mean(axis=1) / H[:, wave < 4500].mean(axis=1)))
    for k in range(h["rank"]):
        # each template divided by its median: shapes are compared, emission lines are cut at the top
        # emission lines are cut at 3.2 times the median, so that the line labels stay free at the top
        axes[0].plot(wave, np.minimum(H[k] / np.median(H[k]), 3.2) + offset * k, lw=0.5,
                     color={blue: "tab:blue", red: "tab:red"}.get(k, "0.35"))
    top = offset * h["rank"] + 2.4
    for name, lam in h_nmf.LINES.items():
        axes[0].axvline(lam, color="0.88", lw=0.5, zorder=0)
        # H beta, [O III] and Mg b are close: their labels are pushed apart
        shift = {"H$\\beta$": -45, "Mg b": 45}.get(name, 0)
        axes[0].text(lam + shift, top - 0.05, name, fontsize=5, rotation=90, ha="center", va="top")
    axes[0].set(xlabel="rest-frame wavelength (Å)", ylabel="normalised flux (offset)", ylim=(0, top), yticks=[],
                title=f"(a) NMF templates (r = {h['rank']}), lines truncated")
    # each template is named after what its shape shows, next to its curve
    names = {blue: "emission lines, blue"}
    names[red] = "red continuum, old stars"
    # the other templates differ by their H alpha line, in emission or not
    for k in set(range(h["rank"])) - {blue, red}:
        line = H[k][np.abs(wave - 6563) < 6].max() / np.median(H[k])
        names[k] = "flat, H$\\alpha$ emission" if line > 1.5 else "blue, absorption lines"
    window = (wave > 6000) & (wave < 8000)
    for k in range(h["rank"]):
        # above the typical level of the curve, not above its emission lines
        y = np.percentile((H[k] / np.median(H[k]))[window], 95) + offset * k + 0.08 * top
        axes[0].text(6000, y, f"{k + 1}: {names[k]}", fontsize=6, ha="left", zorder=5,
                     bbox=dict(facecolor="white", edgecolor="none", pad=0.4))
    axes[1].scatter(share[:, blue], u_r, s=1, alpha=0.4, color="k", lw=0)
    rho = h["links_with_colour"][str(blue)]["spearman_with_u_r"]
    axes[1].set(xlim=(0, 0.25), xlabel=f"share of template {blue + 1}", ylabel="$u-r$ (photometry)",
                title=f"(b) Spectra vs colour ($\\rho = {rho:.2f}$)")
    X, y = e_classify.load()
    idx = np.random.default_rng(0).choice(len(X), 3000, replace=False)
    Y = TSNE(2, perplexity=30, init="pca", random_state=0).fit_transform(StandardScaler().fit_transform(X[idx]))
    for cls, color in zip(range(3), ["tab:orange", "tab:blue", "tab:green"]):
        axes[2].scatter(Y[y[idx] == cls, 0], Y[y[idx] == cls, 1], s=0.8, color=color, lw=0,
                        label=["galaxy", "star", "quasar"][cls])
    axes[2].set(xticks=[], yticks=[], title="(c) t-SNE of the colours")
    axes[2].legend(frameon=False, markerscale=3, loc="upper left", bbox_to_anchor=(1.0, 1.0))
    fig.tight_layout(w_pad=0.8)
    save(fig, "fig5")


if __name__ == "__main__":
    for make in (fig1_roeder, fig2_sdss_1d, fig3_space, fig4_colour, fig5_spectra_and_labels):
        make()
        print(make.__name__, "done", flush=True)
