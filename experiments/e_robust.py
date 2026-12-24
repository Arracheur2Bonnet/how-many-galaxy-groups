"""Part E, complement: why does one Gaussian per class do badly? QDA with the usual covariances against QDA with
robust ones (minimum covariance determinant), which the heavy tails of the classes cannot inflate.

Split 0 is the split of e_classify.py; four other splits show the variability. Writes results/e_robust.json.
"""
import json
from pathlib import Path

import numpy as np
from sklearn.covariance import MinCovDet
from sklearn.discriminant_analysis import QuadraticDiscriminantAnalysis
from sklearn.metrics import balanced_accuracy_score, f1_score, recall_score
from sklearn.model_selection import train_test_split

from experiments.e_classify import load
from galaxies.em import log_gaussian

ROOT = Path(__file__).resolve().parents[1]
STAR = 1


def robust_qda(X_train, y_train, X_test, support=0.9):
    fits = [MinCovDet(support_fraction=support, random_state=0).fit(X_train[y_train == c]) for c in range(3)]
    log_density = log_gaussian(X_test, np.array([f.location_ for f in fits]), np.array([f.covariance_ for f in fits]))
    left_out = float(np.mean(np.concatenate([~f.support_ for f in fits])))
    return (log_density + np.log(np.bincount(y_train) / len(y_train))).argmax(axis=1), left_out


def main():
    X, y = load()
    out = {}
    for seed in range(5):
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, stratify=y, random_state=seed)
        robust, left_out = robust_qda(X_train, y_train, X_test)
        preds = {"QDA": QuadraticDiscriminantAnalysis(reg_param=1e-3).fit(X_train, y_train).predict(X_test),
                 "robust QDA": robust}
        out[seed] = {name: {"macro_f1": float(f1_score(y_test, p, average="macro")),
                            "balanced_accuracy": float(balanced_accuracy_score(y_test, p)),
                            "stars_found": float(recall_score(y_test, p, average=None)[STAR])}
                     for name, p in preds.items()}
        out[seed]["share_left_out_by_robust_fit"] = left_out
        print(seed, round(left_out, 3), {n: round(out[seed][n]["macro_f1"], 3) for n in preds}, flush=True)
    # the share of each class kept by the robust fit is a choice: other values, on split 0
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, stratify=y, random_state=0)
    out["macro_f1_by_support"] = {f: float(f1_score(y_test, robust_qda(X_train, y_train, X_test, f)[0],
                                                          average="macro"))
                                  for f in (0.5, 0.6, 0.75, 0.9, 0.95)}
    print(out["macro_f1_by_support"], flush=True)
    (ROOT / "results" / "e_robust.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
