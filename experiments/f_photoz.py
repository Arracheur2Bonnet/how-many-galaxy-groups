"""Part F: the redshift of a galaxy from its colours alone, with least squares, ridge and the Huber loss.

To see what robustness buys, 5 % of the training redshifts are also pushed 0.10 to 0.25 too high, as if an
emission line had been misidentified; every model is scored on the same clean test set.
Writes results/f_photoz.json and figures/f_*.pdf.
"""
import json
from pathlib import Path

import lightgbm as lgb
import matplotlib.pyplot as plt
import numpy as np
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import KFold, train_test_split
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

from galaxies.robust import huber_irls, predict
from galaxies.sky import main_sample

ROOT = Path(__file__).resolve().parents[1]
DELTA = 1.345    # the lecture's value: 95 % efficiency when the noise is Gaussian
DELTAS = [0.5, 1.0, 1.345, 2.0, 3.0, 5.0, 1e9]  # only for the sensitivity curve, on a validation split
OUTLIER_LEVEL = 0.05  # |dz| / (1 + z) above this is called a catastrophic error


def scores(z_true, z_pred):
    dz = (z_pred - z_true) / (1 + z_true)
    return {"rmse": float(np.sqrt(np.mean(dz ** 2))),
            "nmad": float(1.4826 * np.median(np.abs(dz - np.median(dz)))),
            "outlier_share": float(np.mean(np.abs(dz) > OUTLIER_LEVEL))}


def delta_sensitivity(X, y):
    """NMAD on a validation split of the training set for several delta (1e9 is least squares)."""
    X_fit, X_val, y_fit, y_val = train_test_split(X, y, test_size=0.25, random_state=1)
    return {d: scores(y_val, predict(huber_irls(X_fit, y_fit, d)[0], X_val))["nmad"] for d in DELTAS}


def fit_all(X_train, y_train, X_test, y_test):
    out = {}
    A = np.column_stack([np.ones(len(X_train)), X_train])
    ols = np.linalg.lstsq(A, y_train, rcond=None)[0]
    out["least squares"] = scores(y_test, predict(ols, X_test))
    ridge = RidgeCV(alphas=np.logspace(-4, 3, 30)).fit(X_train, y_train)
    out["ridge"] = scores(y_test, ridge.predict(X_test))
    beta, weights = huber_irls(X_train, y_train, DELTA)
    out["Huber (IRLS)"] = {**scores(y_test, predict(beta, X_test)), "share_downweighted": float(np.mean(weights < 1)),
                           "nmad_validation_by_delta": delta_sensitivity(X_train, y_train)}
    return out, weights, beta


def main():
    gal = main_sample(0.005, 0.35)
    gal = gal[gal["u_r"].between(0.5, 4.0)]
    gal["u_g"], gal["g_r"] = gal["u0"] - gal["g0"], gal["g0"] - gal["r0"]
    gal["r_i"], gal["i_z"] = gal["r0"] - gal["i0"], gal["i0"] - gal["zmag0"]
    X = gal[["u_g", "g_r", "r_i", "i_z", "r0"]].to_numpy()
    y = gal["z"].to_numpy()
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=0)
    scaler = StandardScaler().fit(X_train)
    poly = PolynomialFeatures(2, include_bias=False).fit(scaler.transform(X_train))
    feats = {"linear": (scaler.transform(X_train), scaler.transform(X_test)),
             "quadratic": (poly.transform(scaler.transform(X_train)), poly.transform(scaler.transform(X_test)))}

    rng = np.random.default_rng(0)
    corrupted = y_train.copy()
    bad = rng.random(len(y_train)) < 0.05
    corrupted[bad] += rng.uniform(0.10, 0.25, bad.sum())

    results = {}
    for fname, (A_tr, A_te) in feats.items():
        for label, target in (("clean", y_train), ("5% corrupted", corrupted)):
            res, weights, _ = fit_all(A_tr, target, A_te, y_test)
            if label == "5% corrupted":
                # share of the corrupted redshifts that IRLS down-weights, against the clean ones
                res["Huber (IRLS)"]["downweighted_among_corrupted"] = float(np.mean(weights[bad] < 1))
                res["Huber (IRLS)"]["downweighted_among_clean"] = float(np.mean(weights[~bad] < 1))
            results[f"{fname}, {label}"] = res
            print(fname, label, {m: round(r["nmad"], 4) for m, r in res.items()}, flush=True)
    for loss, extra in (("squared", {}), ("huber", {"alpha": DELTA * 0.02})):  # Huber threshold in units of z
        gbm = lgb.LGBMRegressor(objective="regression" if loss == "squared" else "huber", n_estimators=600,
                                learning_rate=0.05, num_leaves=31, verbose=-1, random_state=0, **extra)
        for label, target in (("clean", y_train), ("5% corrupted", corrupted)):
            results[f"LightGBM ({loss} loss), {label}"] = scores(y_test, gbm.fit(X_train, target).predict(X_test))

    out = {"n_train": len(y_train), "n_test": len(y_test), "outlier_level": OUTLIER_LEVEL, "results": results}
    (ROOT / "results" / "f_photoz.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(results, indent=1))

    # figure: quadratic features, trained on corrupted redshifts
    A_tr, A_te = feats["quadratic"]
    ols = np.linalg.lstsq(np.column_stack([np.ones(len(A_tr)), A_tr]), corrupted, rcond=None)[0]
    beta, _ = huber_irls(A_tr, corrupted, DELTA)
    fig, axes = plt.subplots(1, 2, figsize=(8.5, 3.8), sharey=True)
    for ax, (name, coef) in zip(axes, (("least squares", ols), ("Huber (IRLS)", beta))):
        ax.scatter(y_test, predict(coef, A_te), s=0.5, alpha=0.3, color="k")
        ax.plot([0, 0.3], [0, 0.3], color="tab:red", lw=1)
        nm = results["quadratic, 5% corrupted"][name]["nmad"]
        ax.set(xlim=(0, 0.3), ylim=(0, 0.3), xlabel="spectroscopic z", title=f"{name}, NMAD = {nm:.4f}")
    axes[0].set_ylabel("z from colours")
    fig.suptitle("Trained with 5 % of the redshifts pushed 0.10 to 0.25 too high", fontsize=10)
    fig.tight_layout()
    fig.savefig(ROOT / "figures" / "f_photoz.pdf")
    fig.savefig(ROOT / "figures" / "f_photoz.png", dpi=150)


if __name__ == "__main__":
    main()
