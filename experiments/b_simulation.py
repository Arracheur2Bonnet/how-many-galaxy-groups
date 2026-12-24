"""Part B, complement: does K grow with N because the data have no true K, or because small samples cannot show it?

Samples are drawn from the 12-component mixture fitted on the full SDSS sample, so the true K is known and is
among the candidates; AIC and BIC then choose K with the same protocol as on the real subsamples.
Needs results/b_sdss_1d.json. Writes results/b_simulation.json.
"""
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from experiments.b_sdss_1d import K_MAX, REPEATS, WORKERS, choice

ROOT = Path(__file__).resolve().parents[1]
SIZES = [82, 500, 2000, 5000, 10950]
DRAWS_82 = 300  # small samples are cheap: how often does BIC find so few groups in 82 galaxies?


def at_82(pool, sample):
    rng = np.random.default_rng(1)
    return [p["bic"] for p in pool.map(choice, [(sample(82, rng), K_MAX, 3, seed) for seed in range(DRAWS_82)])]


def main():
    b = json.loads((ROOT / "results" / "b_sdss_1d.json").read_text())
    truth = b["components_full"][str(b["best_full"]["bic"])]
    w, m, s = (np.array([c[k] for c in truth]) for k in ("weight", "mean_1000kms", "sd_1000kms"))

    def sample(n, rng):
        k = rng.choice(len(w), n, p=w / w.sum())
        return rng.normal(m[k], s[k])

    rng = np.random.default_rng(0)
    out = {"true_K": len(truth), "chosen_K_by_size": {}}
    with ProcessPoolExecutor(WORKERS) as pool:
        for n in SIZES:
            picks = list(pool.map(choice, [(sample(n, rng), K_MAX, 3, seed) for seed in range(REPEATS)]))
            out["chosen_K_by_size"][n] = {c: [p[c] for p in picks] for c in ("aic", "bic")}
            print(n, {c: (float(np.median(k)), min(k), max(k)) for c, k in out["chosen_K_by_size"][n].items()},
                  flush=True)
        out["bic_at_82"] = at_82(pool, sample)
    (ROOT / "results" / "b_simulation.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
