"""Part E: star, galaxy or quasar from the colours alone; part G: maps of the colour space.

Generative classifiers (naive Bayes, LDA, QDA, one Gaussian mixture per class fitted with galaxies/em.py) against
discriminative ones (logistic regression, RBF SVM, LightGBM). Hyper-parameters are chosen by 5-fold
cross-validation on the training set only (Optuna for the SVM and LightGBM); the test set is used once.
Writes results/e_classify.json and figures/e_*.pdf.
"""
import json
from pathlib import Path

import lightgbm as lgb
import matplotlib.pyplot as plt
import numpy as np
import optuna
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis, QuadraticDiscriminantAnalysis
from sklearn.linear_model import LogisticRegression
from sklearn.manifold import TSNE
from sklearn.metrics import balanced_accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from galaxies.em import criteria, fit_path, mixture_logpdf
from galaxies.sky import DATA

ROOT = Path(__file__).resolve().parents[1]
CLASSES = ["GALAXY", "STAR", "QSO"]
FEATURES = ["u_g", "g_r", "r_i", "i_z", "r0"]
optuna.logging.set_verbosity(optuna.logging.WARNING)


def load():
    df = pd.read_csv(DATA / "sdss_crb.csv")
    for band, ext in zip(["u", "g", "r", "i", "zmag"], ["u", "g", "r", "i", "z"]):
        df[band + "0"] = df[band] - df["extinction_" + ext]
    df["u_g"], df["g_r"] = df["u0"] - df["g0"], df["g0"] - df["r0"]
    df["r_i"], df["i_z"] = df["r0"] - df["i0"], df["i0"] - df["zmag0"]
    # u fainter than 25 is below the detection limit: the colour u - g is then noise, not signal
    df = df[(df["u"] < 25) & df[FEATURES].abs().lt(50).all(axis=1)]
    return df[FEATURES].to_numpy(), df["class"].map({c: i for i, c in enumerate(CLASSES)}).to_numpy()


class MixturePerClass:
    """Bayes classifier whose class densities are Gaussian mixtures (galaxies/em.py), K chosen by BIC.
    With K = 1 for every class it is QDA."""

    def __init__(self, k_max=12):
        self.k_max = k_max

    def fit(self, X, y):
        self.scaler = StandardScaler().fit(X)
        Xs = self.scaler.transform(X)
        self.models, self.k, self.log_prior = [], [], np.log(np.bincount(y) / len(y))
        for c in range(len(CLASSES)):
            fits = fit_path(Xs[y == c], range(1, self.k_max + 1), n_init=3, floor_scale=1e-3, max_iter=300)
            bic = {K: criteria(f["loglik"], K, Xs.shape[1], (y == c).sum())["bic"] for K, f in fits.items()}
            self.k.append(min(bic, key=bic.get))
            self.models.append(fits[self.k[-1]])
        return self

    def predict(self, X):
        Xs = self.scaler.transform(X)
        scores = np.column_stack([mixture_logpdf(Xs, m) for m in self.models]) + self.log_prior
        return scores.argmax(axis=1)


def tune(make, space, X, y, n_trials):
    cv = StratifiedKFold(5, shuffle=True, random_state=0)

    def objective(trial):
        return cross_val_score(make(space(trial)), X, y, cv=cv, scoring="f1_macro").mean()

    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=0))
    study.optimize(objective, n_trials=n_trials)
    return study.best_params, study.best_value


def main():
    X, y = load()
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, stratify=y, random_state=0)
    rng = np.random.default_rng(0)
    # the SVM costs O(n^2): it is tuned and trained on 8000 training objects
    sub = rng.choice(len(X_train), 8000, replace=False)

    svm_params, svm_cv = tune(lambda p: make_pipeline(StandardScaler(), SVC(**p)),
                              lambda t: {"C": t.suggest_float("C", 1e-2, 1e3, log=True),
                                         "gamma": t.suggest_float("gamma", 1e-3, 1e1, log=True)},
                              X_train[sub], y_train[sub], n_trials=30)
    lgb_params, lgb_cv = tune(lambda p: lgb.LGBMClassifier(**p, verbose=-1, random_state=0, n_jobs=2),
                              lambda t: {"n_estimators": t.suggest_int("n_estimators", 100, 800),
                                         "learning_rate": t.suggest_float("learning_rate", 0.01, 0.3, log=True),
                                         "num_leaves": t.suggest_int("num_leaves", 8, 128, log=True),
                                         "min_child_samples": t.suggest_int("min_child_samples", 5, 100, log=True)},
                              X_train, y_train, n_trials=30)
    logit_params, logit_cv = tune(lambda p: make_pipeline(StandardScaler(), LogisticRegression(**p, max_iter=2000)),
                                  lambda t: {"alpha": t.suggest_float("alpha", 1e-3, 1e3, log=True)},
                                  X_train, y_train, n_trials=15)

    models = {
        "naive Bayes": GaussianNB(),
        "LDA": LinearDiscriminantAnalysis(),
        "QDA": QuadraticDiscriminantAnalysis(reg_param=1e-3),
        "mixture per class (our EM)": MixturePerClass(),
        "logistic regression": make_pipeline(StandardScaler(), LogisticRegression(**logit_params, max_iter=2000)),
        "RBF SVM": make_pipeline(StandardScaler(), SVC(**svm_params)),
        "LightGBM": lgb.LGBMClassifier(**lgb_params, verbose=-1, random_state=0, n_jobs=2),
    }
    results = {}
    for name, model in models.items():
        Xf, yf = (X_train[sub], y_train[sub]) if name == "RBF SVM" else (X_train, y_train)
        pred = model.fit(Xf, yf).predict(X_test)
        results[name] = {"macro_f1": float(f1_score(y_test, pred, average="macro")),
                         "balanced_accuracy": float(balanced_accuracy_score(y_test, pred)),
                         "accuracy": float(np.mean(pred == y_test)),
                         "confusion": confusion_matrix(y_test, pred).tolist()}
        print(f"{name:28s} macro-F1 {results[name]['macro_f1']:.3f}  "
              f"balanced acc {results[name]['balanced_accuracy']:.3f}", flush=True)
    mixture = "mixture per class (our EM)"
    results[mixture]["K_per_class"] = dict(zip(CLASSES, map(int, models[mixture].k)))

    # part G: PCA and t-SNE maps of 3000 objects
    idx = rng.choice(len(X), 3000, replace=False)
    Xs = StandardScaler().fit_transform(X[idx])
    pca = PCA(2).fit(Xs)
    maps = {"PCA": pca.transform(Xs),
            "t-SNE (perplexity 30)": TSNE(2, perplexity=30, init="pca", random_state=0).fit_transform(Xs)}
    out = {"n_train": len(X_train), "n_test": len(X_test), "class_counts": np.bincount(y).tolist(),
           "tuning": {"svm": [svm_params, svm_cv], "lightgbm": [lgb_params, lgb_cv],
                      "logistic": [logit_params, logit_cv]},
           "test": results, "pca_explained_variance": pca.explained_variance_ratio_.tolist()}
    (ROOT / "results" / "e_classify.json").write_text(json.dumps(out, indent=2))

    fig, axes = plt.subplots(1, 2, figsize=(9, 3.8))
    for ax, (name, Y) in zip(axes, maps.items()):
        for c, color in zip(range(3), ["tab:orange", "tab:blue", "tab:green"]):
            ax.scatter(Y[y[idx] == c, 0], Y[y[idx] == c, 1], s=2, color=color, label=CLASSES[c].lower())
        ax.set(title=name, xticks=[], yticks=[])
    axes[0].legend(markerscale=4)
    fig.tight_layout()
    fig.savefig(ROOT / "figures" / "e_maps.pdf")
    fig.savefig(ROOT / "figures" / "e_maps.png", dpi=150)


if __name__ == "__main__":
    main()
