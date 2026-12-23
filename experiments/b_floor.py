"""Part B, complement: does the K chosen by BIC on the full SDSS sample depend on the variance floor?

One search per floor (b_sdss_1d.py does two at its own floor), up to K = 18. Writes results/b_floor.json.
"""
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from experiments.b_sdss_1d import WORKERS, full_path, load_velocities
from galaxies.em import criteria

ROOT = Path(__file__).resolve().parents[1]
FLOORS = [3e-4, 1e-3, 3e-3, 1e-2]


def main():
    v = load_velocities()
    out = {}
    with ProcessPoolExecutor(WORKERS) as pool:
        for scale in FLOORS:
            fits = full_path(v, pool, 0, floor_scale=scale, k_max=18)
            bic = {K: criteria(f["loglik"], K, 1, len(v))["bic"] for K, f in fits.items()}
            best = min(bic, key=bic.get)
            out[scale] = {"min_sd_kms": float(1000 * np.sqrt(scale * v.var(ddof=1))), "best": best, "bic": bic}
            print(scale, best, {K: round(b - bic[best], 1) for K, b in bic.items() if b - bic[best] < 8}, flush=True)
    (ROOT / "results" / "b_floor.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
