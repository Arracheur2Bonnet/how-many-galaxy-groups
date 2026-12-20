# How many galaxy groups?

Code of the Advanced Machine Learning project (MSc DSBA, CentraleSupélec), Nawfel Bouazza.

The course lists the Galaxies dataset of Roeder (1990), 82 velocities of galaxies in the Corona Borealis
region, with the question "How many clusters of galaxies are there?". This project answers it with
Gaussian mixtures fitted by an EM algorithm written from scratch, then asks the same question of the
public SDSS survey in the same part of the sky: along the line of sight (1-D), in space (3-D) and in colour.

The report: [`report/AML_project_Bouazza_galaxies.pdf`](report/AML_project_Bouazza_galaxies.pdf).

## Installation

Python 3.11 or later.

```
python -m venv .venv
.venv\Scripts\activate          (Windows)   or   source .venv/bin/activate
pip install -r requirements.txt
```

## Usage

Run every command from the root of the repository.

```
python fetch_data.py                 # data/ : Roeder, SDSS window, Abell clusters (about 10 MB, no account needed)
python fetch_spectra.py              # data/spectra.npz : 1,500 SDSS spectra on a rest-frame grid (about 250 MB downloaded)
python -m pytest                     # tests of EM, NMF, Huber IRLS and of the geometry
python -m experiments.explore        # first look at the SDSS window
python -m experiments.a_roeder       # part A: the 82 velocities of Roeder (1990)
python -m experiments.b_sdss_1d      # part B: the same question on 10,950 SDSS redshifts
python -m experiments.c_3d           # part C: groups in 3-D, checked against the Abell clusters
python -m experiments.c_eps_sweep    # part C: DBSCAN and single linkage for a range of eps
python -m experiments.c_chance       # part C: chance level with random galaxies
python -m experiments.d_colours      # part D: red and blue galaxies (needs part C)
python -m experiments.e_classify     # part E: star, galaxy or quasar from colours; part G: PCA and t-SNE maps
python -m experiments.f_photoz       # part F: redshift from colours, least squares against Huber
python -m experiments.h_nmf          # part H: NMF of the spectra (needs fetch_spectra.py)
python -m experiments.report_figures # the five figures of the report (run it after all the others)
```

Each experiment writes its numbers to `results/*.json` and its figures to `figures/`. On a busy laptop, set
`OMP_NUM_THREADS=1` (and its OpenBLAS/MKL equivalents): the scripts already run several processes, and
multithreaded linear algebra on top of them slows everything down. Parts C (3-D mixture up to K = 40) and E
(Optuna searches) take the longest, from 20 minutes to about an hour.

## Data

| File | Source | Content |
|---|---|---|
| `data/roeder_galaxies.csv` | Rdatasets, `MASS::galaxies` | 82 velocities (km/s) |
| `data/sdss_crb.csv` | SDSS DR18, SkyServer SQL | every object with a reliable spectroscopic redshift in RA 225–240°, Dec 25–35° (44,775 objects): position, redshift, class, magnitudes, Galactic extinction |
| `data/abell_crb.csv` | NASA/IPAC Extragalactic Database | the 23 Abell clusters of the window, used only to check part C |

The SQL query is in `fetch_data.py`. Only the SDSS main galaxy sample (Petrosian r < 17.77) is used, so that
one selection rule holds for the whole redshift range.

## Code

```
galaxies/em.py     EM for Gaussian mixtures (full covariances), k-means++ and split starts, AIC/AICc/BIC
galaxies/sky.py    sample selection, comoving 3-D positions, matching with known clusters
galaxies/nmf.py    weighted NMF, multiplicative updates (Frobenius and Kullback-Leibler), rank by held-out entries
galaxies/robust.py linear regression with the Huber loss, fitted by IRLS
experiments/       one script per part of the report
tests/             checks of EM, NMF and Huber against scikit-learn, and of the geometry
```

`galaxies/em.py` uses NumPy only; scikit-learn is used in the tests to check it (same log-likelihood and
parameters on simulated data, same AIC and BIC). Choices worth knowing:

- **Guard against collapse.** The eigenvalues of every covariance are kept above a floor λ, relative to the
  variance of the data (10⁻³ in parts A, B, D and E, so that no component is narrower than about 3 % of the overall
  standard deviation; 10⁻⁴ in 3-D). Raising only the eigenvalues below λ is the maximum-likelihood covariance
  under that constraint, so EM stays monotone. With a negligible floor, components sit on two or three galaxies
  and the likelihood grows without bound; part A shows it.
- **Starts.** Several k-means++ starts plus, when K grows by one, two starts from the best fit with K − 1: its
  widest component cut in two, or duplicated with a tiny offset. Since EM is monotone, the duplication start keeps
  the log-likelihood from dropping when a component is added. Random starts did not converge in 1000 iterations
  on the SDSS redshifts.
- **Criteria.** AIC, AICc and BIC in the "minimise" convention of scikit-learn; cross-validated held-out
  log-likelihood in part A.

## Limits

- The SDSS main sample is limited in apparent brightness: far away, only the brightest galaxies are seen, so the
  number of galaxies per redshift mixes real structures and this selection.
- In redshift space, the galaxies of a cluster are spread along the line of sight by their own motions. Part C
  squashes the line of sight by a constant factor, a simple correction that does not undo the effect.
- The Abell catalogue is incomplete for poor groups, so a found group without an Abell counterpart is not
  necessarily wrong.
