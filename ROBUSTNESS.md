# Checks behind the report

The report keeps the results and the checks that change their reading. The other checks are listed here, with the
script that computes them. Numbers come from `results/*.json`.

## Section 3: groups along the line of sight

Roeder's 82 velocities (`a_roeder.py`)

- Cross-validation (paired differences, standard errors over the 82 galaxies): the best value is at K = 4; K = 3 loses
  0.017 ± 0.057 per galaxy and K = 2 loses 0.152 ± 0.086. The one-standard-error rule gives 3 with 10 folds, 3 or 4 with
  20 depending on the random folds, 1 with 5 and 5 with leave-one-out.
- AICc is 418.2 for both K = 5 and K = 6. The 6-component model adds two components on two galaxies each, near 16,100 and
  27,000 km/s.
- Variance floor: BIC gives 3 from 3e-4 to 1e-2 of the variance, and 6 from 1e-4 (46 km/s) downwards, by about 2 units at
  most. With a floor of 1e-6, AIC gives 7.

SDSS, 10,950 velocities (`b_sdss_1d.py`, `b_floor.py`, `b_simulation.py`, `b_chance_1d.py`)

- BIC is lowest at K = 12, with K = 11 and 13 within 5 units, and AIC at K = 24 (of 30 tried), with K = 23 and 25 within 2.
  The two searches taken separately give 11 and 12 for BIC, 22 and 24 for AIC.
- BIC gives 12, 12, 10 and 9 for floors of 3e-4, 1e-3, 3e-3 and 1e-2 of the variance.
- At N = 5,000, the choice of BIC goes from 5 to 13 over the 20 subsamples, and 9 of the 20 reach the bound K = 15 for AIC.
- Three of the 12 components sit at the variance floor (236 km/s).
- A 1-D match with the Abell clusters would prove little: 66 % of the velocity range, and 80 % of the galaxies, lie within
  1,500 km/s of one of the 17 Abell clusters with 0.02 < z < 0.13.

## Section 4: groups in space

(`c_3d.py`, `c_eps_sweep.py`, `c_chance.py`, `c_minsize.py`)

- HDBSCAN recovers 7 to 9 clusters for a squash s between 1 and 5, and 9 from s = 6 to 12; 8 or 9 clusters with 2 to 30
  neighbours; 7 to 9 on 20 random subsets of 90 % of the galaxies.
- With a minimum size of 5 to 40 galaxies, the chance level with random galaxies falls from 5.8 to 1.1.
- In the volume-limited sample, 50 % of the galaxies are noise, and A2061 and A2067 share a group.
- DBSCAN: from 3 Mpc, 63 % of the galaxies are in one group. Single linkage falls from 9 clusters at 1.2 Mpc to 3 at 1.5 Mpc.
- k-means with K = 110 recovers 6 to 9 clusters over ten seeds.
- With the official magnitude limit (applied after the dust correction, 6 % more galaxies), HDBSCAN also recovers 9 clusters.

## Section 5: colours and spectra

(`d_colours.py`, `h_nmf.py`)

- For luminous galaxies alone (-23 < M_r < -21.2), the red-blue boundary only goes from 2.56 to 2.72 between 0.04 < z < 0.06
  and 0.11 < z < 0.13.
- In the colour-magnitude plane BIC prefers six components, the largest number tried. The red sequence rises by 0.10 per
  magnitude brighter, 0.07 at fixed redshift.
- With a fixed cut at u - r = 2.22, the gap between groups and field vanishes for the brightest galaxies (M_r < -22.5), 93 %
  of which are redder than the cut.
- NMF: the error on hidden pixels falls by 58, 23, 6 and 4 % from r = 1 to 5. The Kullback-Leibler loss finds templates 3 and
  2 again (correlations 0.96 and 0.89), not the other two (0.74 and 0.35). The share of template 2 separates galaxies on
  either side of u - r = 2.22 with an AUC of 0.97.

## Section 6: classes and redshifts

The scores hold for objects that the SDSS selected for spectroscopy, which may differ from the rest of the images.

(`e_classify.py`, `e_robust.py`, `f_photoz.py`)

- The robust covariances keep 90 % of each class and set aside 14 % of the objects. The macro-F1 of the robust QDA is
  0.70, 0.75, 0.82, 0.80 and 0.79 when this share is 50, 60, 75, 90 and 95 %.
- Huber makes fewer large errors than least squares in 18 of the 20 splits. When the wrong labels have a random sign, it gains
  little: 1.74 % against 1.80 %.
- The Huber threshold (1.345 residual scales) matters little: from 0.5 to 3 the validation NMAD changes by less than 3 %.
