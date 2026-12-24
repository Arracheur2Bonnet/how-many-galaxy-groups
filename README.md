# How many galaxy groups?

In 1990, Kathryn Roeder published the velocities of 82 galaxies in the Corona Borealis region, a small dataset that
has been used ever since to ask how many groups a sample contains. I fit Gaussian mixtures to it with an EM algorithm
written in NumPy, then ask the same question of the 31,946 galaxies that the Sloan Digital Sky Survey (SDSS) has
measured in the same part of the sky.

The full text is in the [report](report/AML_project_Bouazza_galaxies.pdf) (6 pages). The checks that did not fit in it
are in [ROBUSTNESS.md](ROBUSTNESS.md).

![Number of components chosen by AIC and BIC against the sample size, and the mixtures fitted to the SDSS velocities](figures/fig2.png)

## Results

- Roeder's 82 velocities support at least three groups. BIC chooses three, but on samples of 82 galaxies drawn from a
  mixture of twelve components it also finds three or fewer in 92 % of the cases.
- On the 10,950 SDSS galaxies kept for the same range of velocities, BIC chooses about 12 components and AIC about 24.
  A wide component often covers several clusters, so these are not numbers of clusters.
- In three dimensions, HDBSCAN recovers 9 of the 10 known Abell clusters, against 3.7 for random galaxies. The total
  number of groups depends on the smallest size accepted.
- Galaxies in these groups are more often red (57 % against 41 % outside), also at fixed luminosity.

The report also classifies stars, galaxies and quasars from their colours, estimates redshifts with a Huber regression,
and decomposes 1,472 spectra with a weighted NMF.

## Running the code

It needs Python 3.12 or later. Run every command from the root of the repository.

```
python -m venv .venv
source .venv/bin/activate            # on Windows: .venv\Scripts\activate
pip install -r requirements.txt

python fetch_data.py                 # Roeder, SDSS and Abell tables, about 10 MB
python fetch_spectra.py              # 1,500 SDSS spectra, about 250 MB (only for h_nmf and figure 5)
python -m pytest
python -m experiments.a_roeder       # any script of the table below
```

No account is needed for the downloads. If the SDSS server drops some spectra, run `fetch_spectra.py` again: it only
asks for the missing ones.

| Script in `experiments/` | Section of the report | Content |
|---|---|---|
| `explore` | 2 | first look at the SDSS window |
| `a_roeder` | 3 | the 82 velocities: AIC, AICc, BIC, cross-validation, subsamples, variance floors |
| `b_sdss_1d` | 3 | the same question on the SDSS velocities, for growing samples |
| `b_simulation`, `b_floor`, `b_chance_1d` | 3 | samples with a known K, other variance floors, chance matches in 1-D |
| `c_3d` | 4 | groups in space with six clustering methods, scored on the Abell clusters |
| `c_eps_sweep`, `c_chance`, `c_minsize` | 4 | range of eps, chance level, minimum group size |
| `d_colours` | 5 | red and blue galaxies, inside and outside the groups |
| `h_nmf` | 5 | NMF of the spectra |
| `e_classify`, `e_robust` | 6 | star, galaxy or quasar from the colours; QDA with robust covariances |
| `f_photoz` | 6 | redshift from the colours, least squares against Huber |
| `report_figures` | all | the five figures of the report |

The scripts write their numbers to `results/` and their figures to `figures/`. The saved results are in the repository,
so each script can be run alone. To redo everything, follow the order of the table, with `d_colours` after `c_3d` and
`report_figures` last. `b_sdss_1d`, `c_3d` and `e_classify` take between 20 minutes and an hour. Some of them run
several processes, so set `OMP_NUM_THREADS=1` if the computer slows down.

The algorithms are in `galaxies/`: EM (`em.py`), weighted NMF (`nmf.py`), Huber regression (`robust.py`), and the
sample selection and 3-D positions (`sky.py`). The tests compare the first three with scikit-learn.

## Data

| Table | Source | Content |
|---|---|---|
| Roeder (1990) | `MASS::galaxies`, from Rdatasets | 82 velocities in km/s |
| SDSS DR18 | SkyServer SQL, query in `fetch_data.py` | 44,775 objects with a reliable redshift, RA 225–240°, Dec 25–35° |
| Abell clusters | NASA/IPAC Extragalactic Database | the 23 clusters of the window |

The 78th velocity of the MASS dataset has a typo, given on its help page (26,690 instead of 26,960 km/s).
`fetch_data.py` corrects it.

## Notes on the EM

A component can shrink onto two or three galaxies, and the likelihood then grows without bound. I first added a constant
to the diagonal of the covariances (a ridge), but EM was not monotone anymore. `em.py` raises only the eigenvalues that
are below a floor, which gives the maximum-likelihood covariance under that constraint.

On the full SDSS sample, k-means++ starts and the split of the widest component were not enough: two searches could
differ by 30 units of log-likelihood at the same K, and BIC moved between 12 and 14. `b_sdss_1d.py` therefore splits and
removes every component in turn, and does the whole search twice. The two searches still give 11 and 12 for BIC, and 22
and 24 for AIC, which is why I write "about" above.

## Limits

- The survey only sees the brightest galaxies far away, so the number of galaxies per redshift mixes real structures
  with this selection.
- The motions inside a cluster stretch it along the line of sight. Dividing that axis by a constant only corrects this
  roughly.
- The colours have no K-correction and redden with redshift. ROBUSTNESS.md gives the red–blue boundary for luminous
  galaxies in slices of redshift.
- The Abell catalogue misses poor groups, so a group without an Abell counterpart may still be real.

## License

The code is under the [MIT license](LICENSE). The data keep the terms of their sources.
