"""Part H: galaxy spectra as non-negative mixtures of a few template spectra (NMF), and the link with colour.

Needs data/spectra.npz (python fetch_spectra.py). Writes results/h_nmf.json and figures/h_*.pdf.
"""
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

from galaxies.nmf import heldout_error, nmf
from galaxies.sky import DATA, main_sample

ROOT = Path(__file__).resolve().parents[1]
RANKS = range(1, 9)
REPEATS = 5
R_SHOWN = 4  # rank found below; used to repeat the fit with other starts
LINES = {"[OII]": 3727, "Ca H+K": 3950, "H$\\beta$": 4861, "[OIII]": 5007, "Mg b": 5175, "Na D": 5893,
         "H$\\alpha$": 6563}


def load():
    data = np.load(DATA / "spectra.npz")
    flux, wave, ids = data["flux"], data["wavelength"], data["specobjid"]
    window = (wave > 5300) & (wave < 5700)  # a stretch of continuum without strong lines
    norm = np.nanmedian(flux[:, window], axis=1)
    keep = (norm > 0) & (np.isnan(flux).mean(axis=1) < 0.05)
    flux = flux[keep] / norm[keep, None]
    # noise makes a few pixels slightly negative; NMF models non-negative data, so they are set to 0
    mask = ~np.isnan(flux)
    flux = np.clip(np.nan_to_num(flux), 0, None)
    return flux, mask, wave, ids[keep]


def heldout_for_rank(args):
    r, seed = args
    V, M, _, _ = load()
    return heldout_error(V, r, M, hide=0.1, n_iter=300, seed=seed)


def link_for_start(seed):
    """Correlation of the bluest template's share with u - r, and its AUC, for one random start."""
    V, M, wave, ids = load()
    W, H, _ = nmf(V, R_SHOWN, M, loss="frobenius", n_iter=600, seed=seed)
    scale = np.median(H, axis=1)
    W, H = W * scale, H / scale[:, None]
    k = np.argmax(H[:, wave < 4000].mean(axis=1) / H[:, (wave > 6000) & (wave < 6500)].mean(axis=1))
    u_r = main_sample(0.02, 0.13).set_index("specobjid").loc[ids, "u_r"].to_numpy()
    share = W[:, k] / W.sum(axis=1)
    return float(spearmanr(share, u_r).statistic), float(roc_auc_score(u_r <= 2.22, share))


def main():
    V, M, wave, ids = load()
    # rank chosen on pixels hidden from the fit (matrix completion); one random start is too noisy, so the
    # error is averaged over several choices of hidden pixels and starts
    jobs = [(r, seed) for r in RANKS for seed in range(REPEATS)]
    with ProcessPoolExecutor(6) as pool:
        errors = np.reshape(list(pool.map(heldout_for_rank, jobs)), (len(RANKS), REPEATS))
    heldout = {r: float(e) for r, e in zip(RANKS, errors.mean(axis=1))}
    gains = {r: heldout[r - 1] / heldout[r] - 1 for r in RANKS if r > 1}
    # the smallest rank after which one more template improves the hidden pixels by less than 5 %
    r_best = min([r for r in RANKS if r > 1 and gains.get(r + 1, 0) < 0.05] or [max(RANKS)])
    print({r: round(e, 5) for r, e in heldout.items()}, "chosen r =", r_best, flush=True)

    results = {}
    fits = {}
    for loss in ("frobenius", "kl"):
        W, H, history = nmf(V, r_best, M, loss=loss, n_iter=600, seed=0)
        # each template scaled to unit median, so that the weights are comparable
        scale = np.median(H, axis=1)
        W, H = W * scale, H / scale[:, None]
        fits[loss] = (W, H)
        results[loss] = {"final_divergence": float(history[-1])}

    # link with the colour of part D: share of each template in every galaxy
    gal = main_sample(0.02, 0.13).set_index("specobjid")
    u_r = gal.loc[ids, "u_r"].to_numpy()
    red = u_r > 2.22
    W, H = fits["frobenius"]
    np.savez_compressed(ROOT / "results" / "h_nmf_factors.npz", W=W, H=H, wavelength=wave, specobjid=ids,
                        W_kl=fits["kl"][0], H_kl=fits["kl"][1])
    share = W / W.sum(axis=1, keepdims=True)
    blue_pos = np.argmax(H[:, wave < 4000].mean(axis=1) / H[:, (wave > 6000) & (wave < 6500)].mean(axis=1))
    links = {}
    for k in range(r_best):
        rho = spearmanr(share[:, k], u_r).statistic
        links[k] = {"spearman_with_u_r": float(rho), "auc_blue_vs_red": float(roc_auc_score(~red, share[:, k]))}
    # H alpha emission measured on the spectra themselves, without the templates: equivalent width (Angstrom)
    line, sides = np.abs(wave - 6563) <= 10, ((wave > 6490) & (wave < 6530)) | ((wave > 6600) & (wave < 6650))
    ew = (V[:, line] / np.median(V[:, sides], axis=1, keepdims=True) - 1).sum(axis=1) * (wave[1] - wave[0])
    halpha = {"blue": float((ew[~red] > 3).mean()), "red": float((ew[red] > 3).mean())}
    assert r_best == R_SHOWN
    with ProcessPoolExecutor(6) as pool:
        by_start = list(pool.map(link_for_start, range(10)))
    out = {"links_by_start": by_start, "n_spectra": len(V), "share_with_halpha_above_3A": halpha,
           "heldout_error_by_rank": heldout, "heldout_errors_all": errors.tolist(), "rank": r_best, "losses": results,
           "template_bluest": int(blue_pos), "links_with_colour": links,
           "missing_pixel_share": float(1 - M.mean())}
    (ROOT / "results" / "h_nmf.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=1))

    fig, axes = plt.subplots(1, 3, figsize=(13, 3.6), gridspec_kw={"width_ratios": [1, 2.2, 1]})
    axes[0].plot(list(heldout), list(heldout.values()), marker="o")
    axes[0].axvline(r_best, color="tab:red", ls="--")
    axes[0].set(xlabel="rank r", ylabel="error on hidden pixels", title="Choosing r")
    for k in range(r_best):
        axes[1].plot(wave, H[k] + 1.5 * k, lw=0.6, label=f"template {k + 1}")
    for name, lam in LINES.items():
        axes[1].axvline(lam, color="0.85", lw=0.6, zorder=0)
        axes[1].text(lam, 1.5 * r_best + 0.3, name, fontsize=6, rotation=90,
                     ha="center", va="bottom")
    axes[1].set(xlabel="rest-frame wavelength (Å)", ylabel="flux (shifted)", title=f"NMF templates, r = {r_best}")
    axes[1].legend(fontsize=7, loc="upper right")
    axes[2].scatter(share[:, blue_pos], u_r, s=2, alpha=0.4, color="k")
    axes[2].set(xlabel=f"share of template {blue_pos + 1}", ylabel="$u-r$ (catalogue)",
                title=f"Spearman {links[blue_pos]['spearman_with_u_r']:.2f}")
    fig.tight_layout()
    fig.savefig(ROOT / "figures" / "h_nmf.pdf")
    fig.savefig(ROOT / "figures" / "h_nmf.png", dpi=150)


if __name__ == "__main__":
    main()
