"""Part C, complement: a second chance level, with random galaxies instead of random points of the volume.

Galaxies already sit in dense regions, so a random galaxy is easier to 'recover' than a random point: this is
the stricter baseline. Needs results/c_labels.npz from part C. Writes results/c_chance.json.
"""
import json
from pathlib import Path

import numpy as np

from galaxies.sky import found_groups, main_sample, near_matrix
from experiments.c_3d import Z_MAX, Z_MIN

ROOT = Path(__file__).resolve().parents[1]
DRAWS = 1000


def main():
    gal = main_sample(Z_MIN, Z_MAX)
    labels = np.load(ROOT / "results" / "c_labels.npz")
    # the same redshift range as the Abell clusters that are scored
    pool = np.where(gal["z"].between(Z_MIN + 0.005, Z_MAX - 0.005).to_numpy())[0]
    rng = np.random.default_rng(0)
    out = {}
    for name in labels.files:
        found = found_groups(labels[name], gal)
        if not found:
            out[name] = 0.0
            continue
        centres = np.array(list(found.values()))
        idx = rng.choice(pool, 10 * DRAWS)
        hits = near_matrix(gal["ra"].to_numpy()[idx], gal["dec"].to_numpy()[idx], gal["z"].to_numpy()[idx],
                           centres[:, 0], centres[:, 1], centres[:, 2]).any(axis=1)
        out[name] = float(hits.reshape(DRAWS, 10).sum(axis=1).mean())
        print(f"{name:45s} chance with random galaxies: {out[name]:.2f} of 10", flush=True)
    (ROOT / "results" / "c_chance.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
