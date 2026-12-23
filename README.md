# How many galaxy groups?

Code of the Advanced Machine Learning project (MSc DSBA, CentraleSupélec), Nawfel Bouazza.

The course lists the Galaxies dataset of Roeder (1990), 82 velocities of galaxies in the Corona Borealis
region, with the question "How many clusters of galaxies are there?". This project answers it with
Gaussian mixtures fitted by an EM algorithm written from scratch, then asks the same question of the
public SDSS survey in the same part of the sky: along the line of sight (1-D), in space (3-D) and in colour.

The report: [`report/AML_project_Bouazza_galaxies.pdf`](report/AML_project_Bouazza_galaxies.pdf).
The checks that did not fit in it: [`ROBUSTNESS.md`](ROBUSTNESS.md).

## Installation

Python 3.12 or later (the pinned versions of requirements.txt need it).

```
python -m venv .venv
.venv\Scripts\activate          (Windows)   or   source .venv/bin/activate
pip install -r requirements.txt
```

## Usage

Run every command from the root of the repository.

```
python fetch_data.py                 # data/ : Roeder, SDSS window, Abell clusters (about 10 MB, no account needed)
python fetch_spectra.py              # data/spectra.npz : 1,500 SDSS spectra on a rest-frame grid (about 250 MB; run it again if the server drops files, it only asks for the missing ones)
python -m pytest                     # tests of EM, NMF, Huber IRLS and of the geometry
python -m experiments.explore        # first look at the SDSS window
python -m experiments.a_roeder       # part A: the 82 velocities of Roeder (1990)
python -m experiments.b_sdss_1d      # part B: the same question on 10,950 SDSS redshifts
python -m experiments.b_floor        # part B: the K chosen by BIC for several variance floors
python -m experiments.b_simulation   # part B: BIC and AIC on samples of a mixture whose K is known
python -m experiments.b_chance_1d    # part B: chance level of the match with the Abell clusters
python -m experiments.c_3d           # part C: groups in 3-D, checked against the Abell clusters
python -m experiments.c_eps_sweep    # part C: DBSCAN and single linkage for a range of eps
python -m experiments.c_chance       # part C: chance level with random galaxies
python -m experiments.c_minsize      # part C: HDBSCAN with other minimum group sizes
python -m experiments.d_colours      # part D: red and blue galaxies (needs part C)
python -m experiments.e_classify     # part E: star, galaxy or quasar from colours; part G: PCA and t-SNE maps
python -m experiments.e_robust       # part E: QDA with robust covariances, on five splits
python -m experiments.f_photoz       # part F: redshift from colours, least squares against Huber
python -m experiments.h_nmf          # part H: NMF of the spectra (needs fetch_spectra.py)
python -m experiments.report_figures # the five figures of the report (run it after all the others)
```

Each experiment writes its numbers to `results/*.json` and its figures to `figures/`. On a busy laptop, set
`OMP_NUM_THREADS=1` (and its OpenBLAS/MKL equivalents): the scripts already run several processes, and
multithreaded linear algebra on top of them slows everything down. Parts B (EM search on the full sample), C (3-D mixture up to K = 40) and E
(Optuna searches) take the longest, from 20 minutes to about an hour.

## Data

| File | Source | Content |
|---|---|---|
| `data/roeder_galaxies.csv` | Rdatasets, `MASS::galaxies` | 82 velocities (km/s); the typo of the 78th, given on the help page of the dataset, is corrected by `fetch_data.py` |
| `data/sdss_crb.csv` | SDSS DR18, SkyServer SQL | every object with a reliable spectroscopic redshift in RA 225-240 deg, Dec 25-35 deg (44,775 objects): position, redshift, class, magnitudes, Galactic extinction |
| `data/abell_crb.csv` | NASA/IPAC Extragalactic Database | the 23 Abell clusters of the window, used to check parts B and C, and to set eps for the two baselines marked as tuned |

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
parameters on simulated data, same AIC and BIC).

The likelihood of a mixture has no maximum: a component can shrink onto two or three galaxies and its
likelihood grows without bound (part A shows it). To prevent this, the eigenvalues of every covariance are kept
above a floor, set relative to the variance of the data: 1e-3 in parts A, B, D and E, so no component is narrower
than about 3 % of the overall standard deviation, and 1e-4 in 3-D. I first used a ridge (adding a constant to the
diagonal), but then EM is not monotone anymore. Raising only the eigenvalues below the floor gives the
maximum-likelihood covariance under that constraint, so EM stays monotone.

Random starts did not converge in 1000 iterations on the SDSS redshifts. Each fit therefore keeps the best of
several k-means++ starts, plus two starts from the best fit with K-1 components: one cuts its widest component in
two, the other duplicates it with a tiny offset. With only the first two kinds of start, the best log-likelihood
sometimes dropped when K grew; the duplicated start prevents that, since EM cannot go below where it starts.

On the 10,950 SDSS redshifts this was not enough: two searches could differ by 30 units of log-likelihood at the same
K, and BIC moved between 12 and 14. `experiments/b_sdss_1d.py` therefore splits every component of the K-1 fit, removes
every component of the K+1 fit, splits again, and does the whole search twice. The two searches give 11 and 12 for
BIC, 22 and 24 for AIC, so these numbers should be read as "about 12" and "about 24".

The criteria AIC, AICc and BIC follow the scikit-learn convention (lower is better). Part A also uses the
cross-validated held-out log-likelihood; its standard errors are computed over the 82 galaxies, since repeating the
folds adds no information.

## Limits

- Colours and absolute magnitudes have no K-correction, so the observed colours redden with redshift. Part D gives the
  red-blue boundary in slices of redshift, for all galaxies and for luminous ones only, since the flux limit moves it too.
- The SDSS main sample is limited in apparent brightness: far away, only the brightest galaxies are seen, so the
  number of galaxies per redshift mixes real structures and this selection.
- In redshift space, the galaxies of a cluster are spread along the line of sight by their own motions. Part C
  squashes the line of sight by a constant factor, a simple correction that does not undo the effect.
- The Abell catalogue is incomplete for poor groups, so a found group without an Abell counterpart is not
  necessarily wrong.
