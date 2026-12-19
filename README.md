# How many galaxy groups?

Code of the Advanced Machine Learning project (MSc DSBA, CentraleSupélec), Nawfel Bouazza.

The course lists the Galaxies dataset of Roeder (1990), 82 velocities of galaxies in the Corona Borealis
region, with the question "How many clusters of galaxies are there?". This project answers it with
Gaussian mixtures fitted by an EM algorithm written from scratch, then asks the same question of the
public SDSS survey in the same part of the sky: along the line of sight (1-D), in space (3-D) and in colour.

## Installation

Python 3.11 or later.

```
python -m venv .venv
.venv\Scripts\activate          (Windows)   or   source .venv/bin/activate
pip install numpy pandas scipy matplotlib scikit-learn astropy pytest
```

## Usage

Run every command from the root of the repository.

```
python fetch_data.py                 # downloads the data into data/ (about 10 MB, no account needed)
python -m pytest                     # tests of the EM implementation and of the geometry
python -m experiments.explore        # first look at the SDSS window
python -m experiments.a_roeder       # part A: the 82 velocities of Roeder (1990)
python -m experiments.b_sdss_1d      # part B: the same question on about 11,000 SDSS redshifts
python -m experiments.c_3d           # part C: groups in 3-D, checked against the Abell clusters
python -m experiments.d_colours      # part D: red and blue galaxies (needs the output of part C)
```

Each experiment writes its numbers to `results/*.json` and its figures to `figures/`.
Part B takes about 15 minutes and part C about 20 minutes on a laptop (6 processes); the others take less than 2 minutes.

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
experiments/       one script per part of the report
tests/             checks against scikit-learn and of the geometry
```

`galaxies/em.py` uses NumPy only; scikit-learn is used in the tests to check it (same log-likelihood and
parameters on simulated data, same AIC and BIC). Choices worth knowing:

- **Guard against collapse.** A ridge εI is added to every covariance, with ε relative to the variance of the
  data (no component narrower than about 3 % of the overall standard deviation in parts A and B). Without it,
  components sit on two or three galaxies and the likelihood grows without bound; part A shows it.
- **Starts.** Several k-means++ starts, plus, when K grows by one, a start from the best fit with K − 1 whose
  widest component is cut in two. Random starts did not converge in 1000 iterations on the SDSS redshifts.
- **Criteria.** AIC, AICc and BIC in the "minimise" convention of scikit-learn; cross-validated held-out
  log-likelihood in part A.

## Limits

- The SDSS main sample is limited in apparent brightness: far away, only the brightest galaxies are seen, so the
  number of galaxies per redshift mixes real structures and this selection.
- In redshift space, the galaxies of a cluster are spread along the line of sight by their own motions. Part C
  squashes the line of sight by a constant factor, a simple correction that does not undo the effect.
- The Abell catalogue is incomplete for poor groups, so a found group without an Abell counterpart is not
  necessarily wrong.
