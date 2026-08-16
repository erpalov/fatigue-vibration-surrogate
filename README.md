# Fatigue vibration surrogate pipeline

MATLAB pipeline that generates a synthetic fatigue dataset for non-Gaussian,
non-stationary random loading and trains a surrogate correction to the classical
spectral damage estimates, together with conformal prediction intervals and an
explicit domain-of-applicability check.

This repository contains the **source code** of the study

> A. V. Erpalov, K. A. Khoroshevskiy. *Spectral fatigue damage under
> non-Gaussian, non-stationary random loading: a scale-invariant surrogate
> correction with conformal prediction intervals.* (submitted)

The dataset, the trained networks and the aggregated result tables are published
as a separate data deposit; the field strain-gauge records are published as a
third deposit (see [Data](#data)).

## What the pipeline does

The target quantity of the surrogate is the residual

```
lambda = log10( D_rainflow / D_spectral )
```

between the rainflow reference damage and a spectral estimate. The residual
formulation removes the load scale and the fatigue strength coefficient
analytically, so the network learns only the part of the problem that classical
spectral theory does not describe. The production estimate is a two-stage
cascade: `log10(D/T) = log10(D/T)_TB + lambda_TB(features)`.

The seven stages are executed in order by `run_pipeline.m`:

| # | Stage | File | Purpose |
|---|-------|------|---------|
| 1 | Achievability probe | `achievability_probe.m` | Inversion maps "target -> generator control" (1-D calibrations and the 2-D map of q), achievability cloud of the predictor space |
| 2 | Dataset generator | `gen_stat_nonstat.m` | Inverse Sobol sampling in the descriptor space {q, Sk, Ku, CV_RMS}, synthesis "PSD -> IFFT -> ZMNL -> envelope", rainflow + Goodman + Miner, 41-column table |
| 3 | Bayesian optimisation | `hparam_bayesopt.m` | Hyperparameter search on a stratified subsample of the training processes and a refit of the best configuration |
| 4 | Perceptron | `perceptr.m` | Training of the networks for 4 targets plus ablations and a seed ensemble; conformal calibration; permutation importance; hold-out by quartiles of Su and a |
| 5 | Method comparison | `methods_comparison.m` | Main table "classical methods against the surrogate" on one common test set, non-Gaussian baselines, paired cluster bootstrap |
| 6 | Diversity criteria | `diversity_analysis.m` | K1-K4: coverage of the achievable space, spread of the amplitude shape, growth of the correction with non-stationarity |
| 7 | Field validation | `validation_field.m` | End-to-end check of the surrogate and of the classical methods on real strain-gauge records, with the OOD contour and Parseval QC |

The supporting layer is the library `lib/` (42 functions `fp_*` plus the custom
regression layer `pinballRegressionLayer`): PSD synthesis and analysis, block
statistics, damage models (Bendat/Dirlik/Tovo-Benasciutti/Braccesi/Winterstein),
conformal offsets, domain check, figure export. Every
definition lives in `lib/` exactly once, so the probe, the generator and the
comparison stages are consistent by construction.

## Requirements

* MATLAB **R2025b** (the release used for the published run)
* Statistics and Machine Learning Toolbox
* Signal Processing Toolbox
* Deep Learning Toolbox
* Parallel Computing Toolbox

## Repository layout

```
run_pipeline.m               orchestrator: stage list, run label, run manifest
pipeline_config.m            the single source of all parameters
achievability_probe.m        stage 1
gen_stat_nonstat.m           stage 2
hparam_bayesopt.m            stage 3
perceptr.m                   stage 4
methods_comparison.m         stage 5
diversity_analysis.m         stage 6
validation_field.m           stage 7
lib/                         shared primitives fp_*
docs/pipeline_reference.md   detailed reference: invariants, acceptance checklist, caveats
```

The run artefacts (`logs/`, `figures/`, `results/`), the dataset, the trained
networks and the field records are **not** stored in this repository; they are
created by a run or downloaded from the data deposits.

## How to run

1. **Smoke run** (checks that the whole chain passes end to end). In the header
   of `run_pipeline.m` uncomment the overrides
   `cfg_overrides.gen.N_samples = 2000; cfg_overrides.gen.densify = false;`
   and set `cfg_overrides.bayes.max_evals = 5; cfg_overrides.perc.run_holdout = false;`

2. **Full run**: `stages_to_run = 1:7`, `run_label = 'full'`, then

   ```matlab
   >> run_pipeline
   ```

   The full run takes about ten hours on a workstation with a parallel pool and
   produces about 4.8 million labelled rows.

Stage 1 must be executed **before** stage 2: the inversion of q uses the probe
maps. Every stage can also be started on its own (`>> perceptr`, and so on):
it then reads `pipeline_config()` itself.

## Data

The pipeline reads and writes its artefacts in the repository folder. To run
stages 3-7 without regenerating the dataset, download the data deposit and copy
into the repository root:

* `Fatigue_Dataset_Full.parquet` and `Fatigue_Dataset_Meta.mat` (dataset and its
  metadata),
* `achievability_maps.mat` (probe maps),
* `trained_network_*.mat` and `best_hparams.mat` (trained networks),
* the strain-gauge records `burlak_1.mat`, `burlak_2.mat`, `pogruzchik_1.mat`
  from the field-records deposit (stage 7 only).

The dataset is stored as a single Parquet table with 41 columns; the column
names, units and ranges are documented in `data_dictionary.csv` of the data
deposit. Stage 2 writes the Parquet file itself (during the generation the
chunks are buffered in a working CSV that is removed after the conversion).

Data availability:

* Dataset, trained networks and result tables: Zenodo, DOI `10.5281/zenodo.XXXXXXX` (CC BY 4.0)
* Field strain-gauge records: Zenodo, DOI `10.5281/zenodo.ZZZZZZZ` (CC BY 4.0)
* This source code, archived: Zenodo, DOI `10.5281/zenodo.YYYYYYY` (MIT)

## Reproducing a result of the paper

`reproduce/reproduce_table4.m` in the data deposit rebuilds the main comparison
table of the paper from the published tables without recomputing the pipeline.
To recompute it from the dataset and the networks, place the files listed above
in the repository root and run stage 5:

```matlab
>> methods_comparison
```

## Citation

If you use this code, please cite the paper and the archived software release
(see `CITATION.cff`).

## Licence

MIT, see `LICENSE`. The dataset and the field records are published separately
under CC BY 4.0.

## Acknowledgement

The study was supported by the Russian Science Foundation, grant No. 25-29-20268,
<https://rscf.ru/project/25-29-20268/>.
