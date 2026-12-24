"""The saved results must come from the current data and code: two quick scores are computed again.
Skipped when data/ has not been downloaded."""
import json
from pathlib import Path

import numpy as np
import pytest
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.metrics import f1_score
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
pytestmark = pytest.mark.skipif(not (ROOT / "data" / "sdss_crb.csv").exists(), reason="run fetch_data.py first")


def saved(name):
    return json.loads((ROOT / "results" / f"{name}.json").read_text())


def test_lda_score_is_current():
    from experiments.e_classify import load
    X, y = load()
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, stratify=y, random_state=0)
    score = f1_score(y_test, LinearDiscriminantAnalysis().fit(X_train, y_train).predict(X_test), average="macro")
    assert np.isclose(score, saved("e_classify")["test"]["LDA"]["macro_f1"], atol=1e-6)


def test_hdbscan_labels_are_current():
    from sklearn.cluster import HDBSCAN
    from sklearn.metrics import adjusted_rand_score
    from experiments.c_3d import MIN_PTS, SQUASH, Z_MAX, Z_MIN
    from galaxies.sky import main_sample, positions
    gal = main_sample(Z_MIN, Z_MAX)
    X = positions(gal["ra"], gal["dec"], gal["z"], los_squash=SQUASH)
    labels = HDBSCAN(min_cluster_size=MIN_PTS).fit_predict(X)
    assert adjusted_rand_score(labels, np.load(ROOT / "results" / "c_hdbscan_labels.npy")) > 0.999
