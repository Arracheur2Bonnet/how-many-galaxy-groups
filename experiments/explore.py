"""Step 1: first look at the SDSS Corona Borealis window, and the cleaning it needs.

Writes results/explore.json and figures/explore.pdf.
"""
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from astropy.cosmology import Planck18

ROOT = Path(__file__).resolve().parents[1]
C_KMS = 299792.458


def main():
    df = pd.read_csv(ROOT / "data" / "sdss_crb.csv")
    roeder_z = np.loadtxt(ROOT / "data" / "roeder_galaxies.csv", skiprows=1) / C_KMS
    bands = ["u", "g", "r", "i", "zmag"]

    report = {"n_objects": len(df), "classes": df["class"].value_counts().to_dict()}
    # SDSS writes -9999 for a missing magnitude
    report["missing_magnitudes"] = {b: int((df[b] < -100).sum()) for b in bands}
    report["faint_u_gt_25"] = int((df["u"] > 25).sum())

    gal = df[(df["class"] == "GALAXY") & (df[bands] > -100).all(axis=1)].copy()
    report["galaxies_with_all_magnitudes"] = len(gal)
    report["galaxies_z_lt_0.2"] = int((gal["z"] < 0.2).sum())
    # the SDSS main galaxy sample is limited to Petrosian r < 17.77: beyond, spectra come from other programmes
    report["share_galaxies_petro_r_lt_17.77"] = float((gal["petroMag_r"] < 17.77).mean())

    for b, e in zip(["u", "g", "r", "i", "zmag"], ["extinction_u", "extinction_g", "extinction_r",
                                                  "extinction_i", "extinction_z"]):
        gal[b + "0"] = gal[b] - gal[e]  # corrected for dust in our own galaxy
    gal["u_r"] = gal["u0"] - gal["r0"]
    near = gal[(gal["z"] > 0.01) & (gal["z"] < 0.2)].copy()
    near["M_r"] = near["r0"] - Planck18.distmod(near["z"].to_numpy()).value

    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8))
    bins = np.arange(0, 0.2, 0.002)
    axes[0].hist(near["z"], bins=bins, color="0.6", label=f"SDSS galaxies ({len(near)})")
    ax2 = axes[0].twinx()
    ax2.hist(roeder_z, bins=bins, color="tab:red", alpha=0.7, label="Roeder (82)")
    axes[0].set(xlabel="redshift z", ylabel="SDSS galaxies", title="Same sky window, two samples")
    ax2.set_ylabel("Roeder galaxies", color="tab:red")
    axes[0].legend(loc="upper right", fontsize=8)
    ax2.legend(loc="center right", fontsize=8)

    shell = near[(near["z"] > 0.06) & (near["z"] < 0.085)]
    axes[1].scatter(shell["ra"], shell["dec"], s=1, c=shell["z"], cmap="viridis")
    axes[1].invert_xaxis()
    axes[1].set(xlabel="RA (deg)", ylabel="Dec (deg)", title=f"0.06 < z < 0.085 ({len(shell)} galaxies)")

    main_sample = near[near["petroMag_r"] < 17.77]
    axes[2].scatter(main_sample["M_r"], main_sample["u_r"], s=0.5, alpha=0.3, color="k")
    axes[2].set(xlabel="absolute magnitude $M_r$", ylabel="colour $u-r$", ylim=(0.5, 3.8), xlim=(-17, -24),
                title="Colour-magnitude (main sample)")
    fig.tight_layout()
    (ROOT / "figures").mkdir(exist_ok=True)
    fig.savefig(ROOT / "figures" / "explore.pdf")
    fig.savefig(ROOT / "figures" / "explore.png", dpi=150)

    counts, edges = np.histogram(near["z"], bins=np.arange(0, 0.2, 0.005))
    report["z_histogram_step_0.005"] = {f"{e:.3f}": int(c) for e, c in zip(edges[:-1], counts)}
    report["roeder_z_range"] = [float(roeder_z.min()), float(roeder_z.max())]
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results" / "explore.json").write_text(json.dumps(report, indent=2))
    print(json.dumps({k: v for k, v in report.items() if k != "z_histogram_step_0.005"}, indent=1))


if __name__ == "__main__":
    main()
