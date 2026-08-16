function cfg = pipeline_config()
% PIPELINE_CONFIG - SINGLE CONFIGURATION OF THE PIPELINE (the only source of truth).
%
% The parameters of all seven stages are collected here. The orchestrator
% run_pipeline.m loads the configuration and passes it to the stages; a stage
% function started standalone (without an argument) calls pipeline_config()
% itself. Overrides for a particular run are made in the header of
% run_pipeline.m (the OVERRIDES block) so that the base configuration stays the
% reference.
%
% Criticality tags of the parameters:
%   [CRITICAL] - affects the table schema, the reproducibility or the
%                definitions of the quantities;
%   [MAJOR]    - affects the physics/statistics of the sample or of the training;
%   [MINOR]    - performance or cosmetics.

cfg = struct();

%% ---- Versions and tags ----------------------------------------------------
cfg.vtag = 'v3_3';                       % run version tag (enters the file names)
cfg.version = struct( ...
    'pipeline',  '3.3.2', ...            % version of the pipeline as a whole
    'probe',     '1.2', ...              % achievability_probe.m - achievability probe and calibration maps
    'generator', '3.3', ...              % gen_stat_nonstat.m - dataset generator
    'bayesopt',  '1.4', ...              % hparam_bayesopt.m - hyperparameter search
    'perceptron','2.10', ...             % perceptr.m - network training (targets, ablations, seed ensemble)
    'methods',   '1.3', ...              % methods_comparison.m - method comparison (classical, Braccesi, Winterstein)
    'diversity', '1.1', ...              % diversity_analysis.m - diversity criteria
    'validation','1.1', ...              % validation_field.m - field validation (OOD contour, Parseval QC, windows)
    'csv_schema','3.3');                 % [CRITICAL] table schema: 41 columns (the field name is kept for the metadata consumers)

%% ---- Paths and names of the file artefacts --------------------------------
% The root is the folder that contains this configuration file, so the pipeline
% can be started from any current directory and contains no absolute paths.
root = fileparts(mfilename('fullpath'));
cfg.paths = struct( ...
    'root',    root, ...
    'data',    root, ...                              % dataset/maps/networks live in the root
    'logs',    fullfile(root, 'logs'), ...
    'figures', fullfile(root, 'figures'), ...
    'results', fullfile(root, 'results'));

cfg.files = struct( ...
    'maps',          'achievability_maps.mat', ...
    'dataset',       'Fatigue_Dataset_Full.parquet', ... % main dataset table (Parquet)
    'meta',          'Fatigue_Dataset_Meta.mat', ...
    'mat_full',      'Fatigue_Dataset_Full.mat', ...
    'errlog',        'Error_Log.txt', ...
    'best_hparams',  'best_hparams.mat', ...
    'bayes_result',  'bayesopt_B_result.mat', ...
    'net_DT',        'trained_network_DT.mat', ...
    'net_lambda',    'trained_network_lambda.mat', ...
    'net_lambdaTB',  'trained_network_lambdaTB.mat', ...
    'net_lambdaTB_nonu0', 'trained_network_lambdaTB_nonu0.mat', ... % nu0 ablation (lambda_TB network on 11 features, without nu0)
    'net_lambdaTB_gamma', 'trained_network_lambdaTB_gamma.mat', ... % +gamma_spec ablation (lambda_TB network on 13 features)
    'model_metrics', 'model_metrics.txt');

%% ---- Seeds (all randomness of the pipeline) [CRITICAL] --------------------
cfg.seeds = struct( ...
    'master',        12345, ...     % master seed of the generator (Threefry substreams = ProcessID)
    'probe',         20250707, ...  % separate seed of the probe (disjoint from the generator)
    'split',         42, ...        % group split by ProcessID (perceptron + method comparison)
    'conf_split',    42 + 1, ...    % [MAJOR] derived seed of the val_es/val_cal division
    'net',           42, ...        % initialisation of the weights/batches of trainNetwork
    'perm',          7, ...         % permutation importance
    'boot',          777, ...       % cluster bootstrap of the confidence intervals
    'blend',         12345 + 777, ... % client stream of the probabilistic family blending (u6,u7)
    'mat_redraw',    12345 + 555, ... % [CRITICAL] Threefry stream for redrawing the material after the pre-filter
    'freq_fm',       12345 + 901, ... % [CRITICAL] Threefry stream of the frequency scale and of the FM plan (substream = ProcessID)
    'navg_sub_base', 1e9);          % base of the Threefry substreams for the k-averaging of realisations

%% ---- Signal (end-to-end invariants) [CRITICAL] ----------------------------
cfg.signal = struct( ...
    'fs',        512, ...           % sampling rate, Hz (the same in all stages; fs_ref of the field validation)
    'T_total',   300, ...           % record duration, s - a PARAMETER (the "window length" axis)
    'f_max_plot', 200);             % only the xlim of the plots

%% ---- Single clipping convention for Ku [MAJOR] ----------------------------
% One clip is used for: the envelope/gaps of the generator, the probe metrics,
% the K3 criterion and the shape of the OOD domain of the networks.
cfg.clip = struct('Ku', 25);

%% ---- Stage 1: achievability probe -----------------------------------------
cfg.probe = struct( ...
    'N_cloud',    4000, ...         % configurations of the achievability cloud
    'N_sweep',    24, ...           % nodes per 1-D calibration sweep
    'q2d_delta_grid', [0.30 0.40 0.50 0.60 0.70 0.85 1.00 1.30 2.00], ... % delta axis of the 2-D map of q
    'q2d_rho_n',  14, ...           % nodes along the rho axis (single peak), rho = w/fc, fc=40
    'q2d_sep_n',  12);              % nodes along the separation axis (bimodal)

%% ---- Stage 2: dataset generator --------------------------------------------
cfg.gen = struct( ...
    'N_samples',       100000, ...  % processes of the first pass
    'n_scale_levels',  30, ...      % levels of the scale V per branch
    'PF_nominal',      5.0, ...
    'scale_lo_frac',   0.02, ...
    'target_life_mode','highcycle', ...
    'N_min',           1e3, ...     % [CRITICAL] range of the characteristic life
    'N_max',           1e7, ...
    'target_floor',    1e-12, ...   % floor of the target
    'chunk_size',      2000, ...    % chunk size of the streaming write
    'export_full_mat', true, ...
    'mat_row_limit',   5e6, ...
    ... % --- Material (Su, a, b): ranges and pre-filter [CRITICAL] ---
    ... % The only source of the material ranges: both the first-pass planner
    ... % AND the densification read ONLY from here. a_range = [261, 26543] MPa
    ... % covers real steels (a ~ 10^3 MPa; for 09G2S a = 235*1e7^(1/9)
    ... % ~= 1409 MPa). The coefficient a is sampled LOG-uniformly (the range
    ... % spans two decades; a uniform LHS would move about 90% of the mass into
    ... % the upper decade); Su and b are sampled uniformly. Compatibility
    ... % pre-filter: a triple is rejected if r_min*a*N_max^b > 0.9*Su (then no
    ... % level survives for sure: the survival condition of the lowest level
    ... % V_lo is r*a*N_max^b <= 0.9*Su with r = max|x|/s_unit; for a narrow-band
    ... % Gaussian process at m=9 one has r ~= 2, while burst envelopes reach
    ... % r ~ 6-8). Rejected triples are redrawn from the stream
    ... % cfg.seeds.mat_redraw (deterministically).
    'mat', struct('Su_range', [200 2000], ...
                  'a_range',  [261 26543], ...
                  'b_range',  [-0.333 -0.085], ...
                  'a_log_sampling', true, ...
                  ... % [MAJOR] r_min = 2.5 is a conservative estimate of the actual crest
                  ... % factor: it rejects and redraws the guaranteed "dead" triples
                  ... % (those without a surviving level) IN ADVANCE, before the synthesis
                  ... % of realisations (the expected share of dead processes is <= 10%,
                  ... % the warning threshold is lower).
                  'prefilter', struct('enable', true, 'r_min', 2.5, 'max_iter', 200)), ...
    ... % --- Goodman convention [CRITICAL] ---
    'goodman_mode',    'no_benefit', ... % PRIMARY label (column 17): 'no_benefit' (safety contour) | 'full_benefit'
    'goodman_write_alt', true, ...       % also write the ALTERNATIVE label (column 33, Target_log_D_T_alt)
    'cycle_N_floor_mode','off', ...      % 'off' | 'clamp'
    'N_floor_cycle',   1e3, ...
    ... % --- PSD estimation of the branches ---
    'psd_method',      'welch', ...
    'welch_nseg',      6, ...
    'welch_overlap',   0.5, ...
    'dc_nyquist_full_variance', false, ...
    ... % --- Sampling scheme ---
    'use_maps',        true, ...    % read achievability_maps.mat (otherwise the built-in fallback)
    'use_q2d',         true, ...    % two-dimensional inversion q_real(q_psd, delta)
    'densify',         true, ...
    'densify_rounds',  2, ...
    'densify_frac',    0.15, ...
    ... % --- Target box (achievability limits) ---
    'tgt_q_lo',        0.03, ...
    ... % [CRITICAL] the upper target q = 0.93: the field records give q = 0.77-0.91;
    ... % achievability is provided by the bimodal primitive fp_psd_bimodal
    ... % (the probe maps reach about 0.93).
    'tgt_q_hi',        0.93, ...
    'tgt_Sk_hi',       1.8, ...
    'tgt_Ku_lo',       2.4, ...
    'tgt_Ku_hi',       25.0, ...
    'tgt_CV_hi',       0.75, ...
    'Ku_marg_floor',   2.32, ...
    'Ku_marg_ceil',    20.0, ...
    ... % --- Zone of class 2 (Winterstein) [MAJOR] ---
    'class2_Sk_max',   0.85, ...    % targets with a larger |Sk| go to classes 3/4
    'class2_Ku_max',   6.0, ...     % upper limit of the zone in marginal Ku
    'wint_tol_Sk',     0.5, ...     % tolerances for the accuracy control of Winterstein
    'wint_tol_Ku',     1.5, ...
    ... % --- Probabilistic blending of the families at the junctions [MAJOR] ---
    'blend_q_band',    [0.38 0.52], ... % transition zone single peak <-> bimodal
    'blend_cv_band',   [0.40 0.50], ... % transition zone low-CV <-> high-CV envelope families
    'colored_every',   12, ...          % every 12th bimodal candidate becomes a coloured 1/f^beta
    ... % --- Boundary artefacts ---
    'nchar_tol',       1e-6, ...    % diagnostic tolerance for Nchar < N_min*(1-tol)
    'vhi_shrink',      true, ...    % V_hi := V_hi*(1-nchar_tol): the end Nchar >= N_min in a machine-reliable way
    'filter_over_unit', false, ...  % true: rows with log10(D/T)>0 are not written (by default only flagged)
    ... % --- Averaging of k realisations [MAJOR] ---
    'navg_enable',     true, ...
    'navg_frac',       0.02, ...    % share of processes with averaging (deterministic in ProcessID)
    'navg_k',          5, ...       % realisations per configuration
    ... % --- Scale of the frequency axis of the process [CRITICAL] ---
    ... % The log-uniform fscale multiplies ALL characteristic frequencies of the
    ... % reference shape (fp_psd_from_plan, axis fr=f/fscale): q/gamma/Sk/Ku/CV
    ... % are invariant, while nu0/f_dom scale with it. The range down to 0.01
    ... % covers the field values nu0 = 0.29-2.8 Hz (with reference nu0 ~ 25-160
    ... % Hz); the lower bound keeps nu0*T >= about 60 cycles per window (label
    ... % statistics; see the label-noise block of stage 2).
    'fscale_range',    [0.01 1.0], ...
    ... % --- Frequency-modulating warp of the time axis of branch 2 [CRITICAL] ---
    ... % "Variable machine speed": fp_time_warp driven by a speed envelope
    ... % (families 1-4). It makes CV_v0 a design variable; the field range
    ... % CV_v0 = 0.12-0.77 is covered; only_share is the share of "FM only" rows
    ... % with a damped amplitude modulation (the corner "low CV_RMS + high
    ... % CV_v0" observed on the all-terrain vehicle). Anti-aliasing: the maximum
    ... % instantaneous frequency <= 0.45*fs (guard in the generator).
    'fm', struct('share', 0.45, ...      % P(FM applied to a branch-2 process)
                 'only_share', 0.40, ... % of those: the share of "FM only" (am_gain 0.05..0.40)
                 'gain', [0.4 1.2], ...  % gain of the speed variation: rate=1+g*(env/mean-1)
                 'depth', [0.35 0.95], ... % depth of the speed envelope (fp_envelope_family)
                 'rate_lo', 0.40, ...    % lower clip of the rate
                 'rate_hi', 2.50, ...    % upper clip (before the anti-aliasing cap r_cap)
                 'oversample', 4), ...   % band-limited upsampling by interpft during the warp
    ... % --- Warning threshold for dead processes ---
    'dead_share_warn', 0.10);       % soft reference share of processes with valid_count=0

%% ---- Stage 3: Bayesian optimisation of the hyperparameters -----------------
cfg.bayes = struct( ...
    'variant',          'B', ...    % 'B' - manual bayesopt over 6 axes (recommended) | 'A' - fitrnet auto
    'n_proc_subsample', 12000, ...  % processes in the stratified subsample (ONLY from the train processes)
    'max_evals',        30, ...     % iteration budget of bayesopt
    'subsample_seed',   42);        % seed of the stratified subsample/search split

%% ---- Stage 4: perceptron ----------------------------------------------------
cfg.perc = struct( ...
    'exclude_floored',  true, ...
    'run_holdout',      true, ...   % 8 additional trainings (quartiles of Su/a, top/bottom)
    'use_bayesopt',     true, ...   % load best_hparams.mat
    'arch_depth',       3, ...      % defaults used when best_hparams.mat is absent
    'arch_width',       128, ...
    'arch_dropout',     0.05, ...
    'arch_lr',          1e-3, ...
    'arch_L2',          1e-4, ...
    'arch_minibatch',   512, ...
    ... % --- Calibration/asymmetry [MAJOR] ---
    'conformal_alpha',  0.10, ...          % 1-alpha coverage of the intervals (split conformal)
    'conformal_cal_frac', 0.5, ...         % [MAJOR] share of the validation PROCESSES in val_cal
    ...                                    % (conformal calibration only); the rest is val_es
    ...                                    % (early stopping + permutation importance). The
    ...                                    % division is group-wise and deterministic
    ...                                    % (cfg.seeds.conf_split).
    'pinball_tau',      0.65, ...          % quantile of the pinball loss (shift against underestimation)
    'pinball_targets',  {{'lambda_TB'}}, ... % targets for which a pinball variant of the network is trained
    ... % --- nu0 ablation [MAJOR] ---
    'ablate_nu0',       true, ...          % ADDITIONALLY train lambda_TB on 11 features (without nu0):
    ...                                    % lambda is invariant to a stretching of the time axis, and the
    ...                                    % raw nu0 (Hz) pushes the field records into extrapolation
    ...                                    % without a physical need. The production cascade is NOT
    ...                                    % changed; stages 5/7 read this network softly.
    ... % --- Exclusion of rows with log10(D/T)>0 from training/evaluation ---
    'exclude_over_unit', true, ... % physically meaningless rows D/T>1 stay outside train/val/test
    ... % --- Ablation of the feature gamma_spec (alpha2) ---
    ... % The production input does not contain gamma_spec (12 features); the
    ... % irregularity factor modulates rainflow/NB directly, so its contribution
    ... % is checked by a SIXTH network for lambda_TB on 13 features (the same
    ... % split, seed and hyperparameters).
    'ablate_gamma',     true, ...
    ... % --- Small seed ensemble of the production target ---
    ... % Epistemic component: per-seed R2 + R2 of the ensemble mean + mean
    ... % between-seed spread of the predictions (sigma_seed). The production
    ... % network REMAINS a single one (the first seed), so the cascade of stages
    ... % 5/7 does not change.
    'ens_seeds',        [42 43 44], ...
    ... % --- Clustered confidence intervals ---
    'boot_B',           400);      % bootstrap replications over processes

%% ---- Stage 5: method comparison ---------------------------------------------
cfg.methods = struct( ...
    'danger_thr',       0.3, ...    % threshold of an "unsafe underestimation", decades (about 2x in life)
    'boot_B',           400, ...
    'restrict_to_test', true, ...   % [MAJOR] main table: ALL methods on ONE test set
    ...                             % (the same rows, the same processes); the full-data table of
    ...                             % the classical methods is written separately
    ...                             % (methods_full_data_table_<vtag>.csv, for reference).
    'production_column', true, ...  % column "TB + network(lambda_TB)" when trained_network_lambdaTB.mat exists
    ... % --- Non-Gaussian baselines of the main table ---
    'braccesi_column',   true, ...  % "TB x Braccesi(Sk,Ku)" in ALL rows of the main table (valid everywhere)
    'wint_analytic',     true, ...  % analytical Winterstein-Hermite (Rayleigh/Dirlik) - a SEPARATE table
    ...                             % methods_nongauss_table on the monotonicity submask (the common mask is NOT narrowed)
    'wint_da',           0.005, ... % amplitude grid of the analytical Winterstein integral
    'wint_a_max',        8);        % upper limit of the grid (in sigmas of the carrier)

%% ---- Stage 6: diversity criteria --------------------------------------------
cfg.div = struct( ...
    'K3_legacy_box',    [0 1; 3 10; 0 1.5], ... % nominal box {q,Ku,CV} - for reference only
    'K4_nbins',         9);

%% ---- Stage 7: field validation [CRITICAL] -----------------------------------
% The data files are checked BY THE STAGE ITSELF: when absent it returns the
% status skipped with a clear message (the pipeline does not fail). NOTE: run it
% ONLY on networks trained on the CURRENT dataset - if the material of the record
% (a) lies outside the training range of the network the prediction is
% meaningless; the stage checks 'a' against the network domain and warns
% explicitly.
cfg.valid = struct( ...
    'files', {{'burlak_1.mat', 'burlak_2.mat', 'pogruzchik_1.mat'}}, ...
    'labels', {{'All-terrain vehicle, record 1', 'All-terrain vehicle, record 2', 'Front loader'}}, ...
    'expected_rows', [1320704 1836928 94208], ... % passport of the records (UPDATE when the files are replaced)
    'expected_fs', 1024, ...                      % nominal sampling rate of the strain gauges, Hz
    'data_dir', root, ...                 % directory of the strain-gauge .mat files (the root by default)
    'unit', 'MPa', ...                    % TO BE CONFIRMED: units of data; MPa is assumed (max ~= 295 at a yield stress of 300)
    'material', struct('name', '09G2S', 'Su', 475, 'sigma_y', 300, 'sigma_m1', 235, ...
                       'm', 9, 'N_base', 1e7, 'a', [], 'b', []), ... % a,b are computed IN THE CODE: b=-1/m; a=sigma_m1*N_base^(1/m)
    'sn_below_knee', 'extend', ...        % 'extend' (main, consistent with training) | 'cutoff' | 'haibach' - the classical methods use all three
    'goodman_mode_primary', 'no_benefit', ... % primary label of the training; full_benefit is an extra column
    'window_T', 300, ...                  % windows of the features/predictions, s (= T of the training)
    'min_window_T', 60, ...               % shorter windows are dropped with a log entry; [60,300) are processed with the flag is_short
    'fs_ref', 512, ...                    % = cfg.signal.fs (the training rate)
    'f_hi', 'auto', ...                   % upper limit of the analysis band: 'auto' | a number, Hz
    'mean_mode', 'center', ...            % 'center' - ONLY the constant is removed, as in training
    'detrend_mode', 'none', ...           % 'linear' - a sensitivity option
    'peak_refine', 4, ...                 % [MAJOR] band-limited refinement of the peaks by a factor k (interpft) before
    ...                                   % rainflow: at fs_ref/nu0 ~ 13 the clipping of the peaks gives up to
    ...                                   % about 0.04 decades of underestimation at m=9 (verified numerically); 1 = off
    'wint_variant', 'both', ...           % 'hermite' | 'ranks' | 'both' (method 3)
    'class_thr_Ku', 3.5, ...              % threshold of the verbal classification "non-Gaussian" (TO BE CONFIRMED:
    ...                                   % about 10 sigma of the sampling spread of Ku for a 300 s Gaussian record)
    ... % --- Hard OOD threshold on the magnitude of the excess (IQR) ---
    ... % Complements the binary is_ood with a graded quantity: the exceed of a
    ... % window is empirically predictive of the |error| of the cascade (figure
    ... % validation_exceed_err). Above the threshold the prediction is REJECTED
    ... % (is_ood_hard=1): the number is printed but marked as being outside the
    ... % applicability domain.
    'ood_exceed_hard', 8, ...
    'class_thr_CV', 0.15);                % threshold "non-stationary by CV_RMS" (TO BE CONFIRMED: about 2-3 times
    ...                                   % the base CV_RMS of the stationary branch of the dataset)

%% ---- Figures: export policy [CRITICAL] ---------------------------------------
% REASON FOR THIS POLICY. A vector PDF export of a heavy 3-D scene WITH
% TRANSPARENCY terminates the MATLAB process ABNORMALLY (not through an error
% that try/catch could trap, but through a std::terminate() of the whole
% process): the vector pipeline decomposes the transparent 3-D scene into a
% triangular mesh (draw2d::TriangleWeldingPainter -> QPicture -> QDataStream ->
% QByteArray), the buffer grows until the memory is exhausted and qBadAlloc
% follows. Observed on R2025b (figure div_K3_cloud, about 5.5 thousand
% transparent 3-D markers, an RDP session with software rendering). The raster
% paths (PNG and PDF with ContentType='image') of the same figure work normally.
% SOLUTION. fp_savefig evaluates the scene BEFORE the export and selects the PDF
% mode itself: light 2-D scenes go to vector (publication quality), heavy or 3-D
% scenes with transparency go to a raster inside the PDF. Manual control is
% provided by the fields below.
% The thresholds are calibrated on an observed R2025b run: 2-D scenes with
% transparency and about 9.7 thousand markers (perceptron panels) and about 12
% thousand (probe clouds) were exported as vector without problems, whereas the
% 3-D scene with about 5.5 thousand transparent markers (div_K3_cloud) killed
% the process. Hence a generous limit for 2-D, a strict one for 3-D and a
% complete ban on vector for 3-D with transparency.
cfg.fig = struct( ...
    'pdf_mode',        'auto', ...  % 'auto' | 'vector' (forced) | 'image' (forced) | 'off' (no PDF)
    'png_resolution',  300, ...     % dpi of the PNG (requirement for the illustrations)
    'pdf_resolution',  300, ...     % dpi of the raster PDF (pdf_mode='image')
    'vector_limit',    20000, ...   % primitives in a 2-D scene, above which a raster PDF is used (a threshold with a margin
    ...                             % over the verified case: the perceptron panels with about 1.9e4 2-D primitives with
    ...                             % transparency were exported as vector without problems in the same session)
    'vector_limit_3d', 1500, ...    % primitives in a 3-D scene, above which a raster PDF is used
    'allow_vector_alpha_3d', false, ... % true restores the crashing behaviour (3-D + transparency to vector). Do NOT enable.
    'max_scatter_points', 6000);    % [MAJOR] cap on the number of points in the scatter clouds (deterministic
    ...                             % thinning by fp_thin_idx in stages 4/6/7). Without the cap, at
    ...                             % N_samples=1e5 a perceptron panel receives about 4.7e5 markers:
    ...                             % the raster would be drawn, but slowly and with a risk of running out
    ...                             % of memory. The cap does NOT affect any numbers, metrics or tables -
    ...                             % only the drawing.

%% ---- Logging -----------------------------------------------------------------
cfg.log = struct('echo', true);     % duplicate the log to the console

end
