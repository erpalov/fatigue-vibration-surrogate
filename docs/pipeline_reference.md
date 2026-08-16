# Pipeline reference

Technical reference of the fatigue surrogate pipeline: architecture, invariants,
run order, acceptance checklist and the caveats of the method. The user-facing
overview is in the top-level `README.md`.

Synthetic generator of fatigue datasets and training of surrogate networks that
predict the fatigue life of metal structures under random vibration loading. The
application area is transport and special-purpose machinery (front loaders,
all-terrain vehicles) and the assessment of the remaining life at the design
stage, with a field validation on strain-gauge records of structures made of
09G2S steel.

Scientific setting: the classical spectral methods (narrow-band Bendat, Dirlik,
Tovo-Benasciutti) systematically underestimate the damage of non-Gaussian and
non-stationary processes; the surrogate network recovers the missing correction.
The target quantity is the residual `lambda = log10(D / D_NB)` with respect to
the narrow-band Bendat baseline (this analytically cancels the load level and
the material parameters and leaves the spectral and distributional signal; the
leading predictor is the kurtosis Ku). The production estimate is the cascade
`log10(D/T) = log10(D/T)_TB + lambda_TB(features)`.

---

## 1. Architecture

The orchestrator `run_pipeline.m` executes 7 stages in order with a check of the
input artefacts, error trapping, timings and the writing of a run manifest. The
only source of parameters is `pipeline_config.m` (the stages contain no numeric
literals of the ranges). Every stage can also be started standalone (without an
argument it reads the configuration itself).

| # | Stage | File | Purpose |
|---|-------|------|---------|
| 1 | Achievability probe | `achievability_probe.m` | Inversion maps "target -> generator control" (1-D calibrations and the 2-D map of q), achievability cloud of the predictor space |
| 2 | Dataset generator | `gen_stat_nonstat.m` | Inverse Sobol sampling in the target space {q, Sk, Ku, CV_RMS}, synthesis "PSD -> IFFT -> ZMNL -> envelope", rainflow + Goodman + Miner, 41-column table |
| 3 | Bayesian optimisation | `hparam_bayesopt.m` | Hyperparameter search on a stratified subsample of the training processes; refit of the best configuration on the full training set |
| 4 | Perceptron | `perceptr.m` | Training of the networks for 4 targets (D/T, lambda, lambda_Dirlik, lambda_TB) plus ablations (without nu0, with gamma_spec) and a seed ensemble; conformal calibration; permutation importance; hold-out by the quartiles of Su and a |
| 5 | Method comparison | `methods_comparison.m` | Main table "classical methods against the surrogate" on one common test set (Gaussian/non-Gaussian x stationary/non-stationary), non-Gaussian baselines (Braccesi, analytical Winterstein), paired cluster bootstrap |
| 6 | Diversity criteria | `diversity_analysis.m` | K1-K4: coverage of the achievable space, spread of the amplitude shape, the "fan" of lambda versus CV_RMS |
| 7 | Field validation | `validation_field.m` | End-to-end check of the surrogate and of the classical methods on real strain-gauge records; OOD contour, Parseval QC, per-window summary |

The supporting layer is the library `lib/` (42 functions `fp_*` plus the custom layer `pinballRegressionLayer`): PSD synthesis
and analysis, block statistics, damage models (Bendat/Dirlik/Tovo-Benasciutti/
Braccesi/Winterstein), conformal offsets, domain check, figure export and so on.
The definitions of the statistics and of the damage formulae live in `lib/`
exactly once, so the probe, the generator and the comparison stages are
consistent by construction.

---

## 2. Key invariants

- **The target quantity is the residual lambda.** The direct quantity `D/T` is
  algebraically tied to the load scale anchor; the residual lambda with respect
  to a spectral baseline restores the spectral and distributional signal and
  gives an honest permutation importance.
- **Kurtosis is the leading predictor.** The identity `Ku_Z = Ku_x * chi4` means
  that the global kurtosis encodes both the non-Gaussianity of the marginal and
  the amplitude intermittency.
- **Multiplicative non-stationarity.** The envelope modulation scheme preserves
  the clean factorisation of CV_RMS and the analytical contribution to the
  kurtosis through chi4.
- **Frequency-modulating warp of the time axis** (`fp_time_warp`, the "variable
  machine speed") makes CV_v0 a design variable and covers the field range of
  frequency-modulated patterns.
- **Scale of the frequency axis** `fscale` (log-uniform, a separate stream)
  covers the field values nu0 = 0.3-3 Hz without changing the physics of the
  shapes: the shape features are scale invariant.
- **Data isolation.** A group split by `ProcessID` (train/val/test never share a
  process); the normalisation mu/sigma uses train only; the Bayesian
  optimisation uses a subsample of the training processes only; the conformal
  calibration uses a dedicated `val_cal` isolated from the early stopping; the
  field records are used in stage 7 only.
- **Domain of the network.** Every network file receives a `domain` structure
  (percentiles of the features over train plus an alphaShape of the cloud
  {q, Ku, CV_RMS}); stages 5 and 7 check the applicability through
  `fp_domain_check`. Extrapolation in the material parameter `a` is forbidden -
  stage 7 warns explicitly when the material of a record lies outside the
  training corridor.
- **Goodman convention** - `no_benefit` (compressive cycles receive no reduction
  of their damaging effect): a conservative, publishable choice for critical
  applications. The alternative label is computed from the same rainflow set.
- **Table schema: 41 columns**, and the downstream scripts read the columns BY
  NAME. The column definitions are synchronised between `csv_var_names`, the
  assembly of the table and `fp_load_dataset`.
- **Determinism.** All random operations use Threefry substreams derived from the
  master seed (`cfg.seeds.master`); the substream is the ProcessID, so the result
  does not depend on the chunking or on the number of workers. The thinning of
  the scatter clouds is deterministic (a step, not a random draw).
- **A single figure export point** - `fp_savefig` (scene analysis: number of
  primitives, 3-D view, transparency -> choice between a vector and a raster
  PDF).

---

## 3. Run order

1. **Smoke run** (a fast check that the whole chain passes): in the header of
   `run_pipeline.m` uncomment the overrides `cfg.gen.N_samples = 2000`,
   `cfg.gen.densify = false`, `cfg.bayes.max_evals` about 5,
   `cfg.perc.run_holdout = false`.
2. **Full run:** `stages_to_run = 1:7`, `run_label = 'full'`.

The probe maps (stage 1) must be recomputed BEFORE the generator: the inversion
of q uses the bimodal primitive `fp_psd_bimodal`.

---

## 4. Acceptance checklist of a full run

1. **Stage 1:** the map `q_bi(sep)` reaches at least 0.90 at sep = 220 Hz (see
   the probe log).
2. **Stage 2:** the share of completely "dead" processes is at or below the
   reference `cfg.gen.dead_share_warn` (a soft threshold: the parameters are not
   tuned automatically, only a warning is issued); the Parseval ratio of the
   synthesis is 1 +/- 3e-5; the log of the realised fscale and warp values is
   normal.
3. **Stage 4:** the training domain of the production network (p0.5-p99.5)
   covers the target ranges of q, nu0 and CV_v0 (see `domain` in the network
   file); the reference value R2(lambda_TB) >= 0.985 on the test set; the
   coverage of the conformal intervals on the test set lies inside the tolerance
   `[1 - alpha - 0.02, 1]`.
4. **Stage 5:** the main table contains the classical methods and Braccesi on
   one common test set (identical N_rows/N_proc inside a group - checked by an
   assert); the file `methods_nongauss_table_<vtag>.csv` exists; the validity
   share of the Winterstein baseline and `share_dirlik_guard` appear in the log;
   the paired bootstrap of the cascade against Tovo-Benasciutti and Dirlik is
   present.
5. **Stage 7:** the share of windows inside the domain is above zero;
   `is_ood_hard` marks the records outside the applicability domain; the figure
   `validation_exceed_err` exists; both Parseval ratios appear in the log and the
   time-domain one lies inside the tolerance.
6. **Overall honesty:** the coverage of the conformal intervals on the test set
   is between 0.89 and 0.91.

---

## 5. Caveats of the method

- **The achievability cloud of the probe (K3) is built without the
  frequency-modulating warp:** the warp moves the realised q upwards, so the K3
  coverage estimate is conservative.
- **The inversion of q for the warped rows** has a systematic upward shift (the
  maps are built without the warp); the coverage is controlled through the
  REALISED values (K1-K4) rather than through the accuracy of the inversion.
- **The label at small nu0*T** (a strong downward scaling of the frequency axis)
  is noisier - it is controlled through the label-noise block of stage 2 (the
  median standard deviation across the realisations).
- **The rainflow amplitude histograms** of modulated and impulsive processes
  differ even at identical descriptors, which is relevant for off-road loading
  domains.
- **Extrapolation in the material parameter `a`** beyond the training corridor is
  not supported (the hold-out on the upper quartile of a shows a collapse of the
  quality) - stage 7 catches this.
- **The field validation is semi-blind:** the domain of the generator was tuned
  to the ranges of the FEATURES of the field records. The loader serves as a
  negative control (a short record, out of domain by its shape) - outside the
  domain the surrogate correctly falls back to the baseline.

---

## 6. Contents of the source archive

Stages: `achievability_probe.m`, `gen_stat_nonstat.m`, `hparam_bayesopt.m`,
`perceptr.m`, `methods_comparison.m`, `diversity_analysis.m`,
`validation_field.m`.
Orchestration: `run_pipeline.m`, `pipeline_config.m`.
Library `lib/` - 42 functions `fp_*` plus the custom layer `pinballRegressionLayer`.
Documentation: `README.md`, `docs/pipeline_reference.md`.

The datasets, the trained networks, the probe maps, the field records, the
results and the figures are NOT part of the source archive: the dataset and the
networks are reproduced by running stages 1 to 7, and the published artefacts are
available from the data deposits (see `README.md`).

**Environment requirements:** MATLAB R2025b; Statistics and Machine Learning
Toolbox, Signal Processing Toolbox, Deep Learning Toolbox, Parallel Computing
Toolbox.
