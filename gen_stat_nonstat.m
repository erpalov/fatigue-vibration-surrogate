function R = gen_stat_nonstat(cfg)
%% =========================================================================
% gen_stat_nonstat.m - GENERATOR OF THE FATIGUE DATASET
% (stage 2 of the pipeline; called by run_pipeline.m or standalone without an
% argument)
%
% PURPOSE. Inverse Sobol sampling in the target space {q, Sk, Ku, CV_RMS} (using
% the probe calibrations) -> synthesis of realisations "PSD -> IFFT -> ZMNL ->
% envelope" -> rainflow + Goodman + Miner on 2 branches x 30 intensity levels ->
% streaming write of the table. The table schema has 41 columns (see
% csv_var_names below); the downstream scripts read the columns BY NAME.
%
% MATERIAL (Su, a, b):
%   * The material ranges live in the SINGLE source cfg.gen.mat: the first-pass
%     planner and the densification read ONLY from there (this file contains no
%     numeric literals of the ranges).
%   * a_range = [261, 26543] MPa covers real steels (for 09G2S
%     a = 235*1e7^(1/9) ~= 1409 MPa); a is sampled LOG-UNIFORMLY (the range
%     spans two decades; a uniform LHS would move about 90% of the mass into the
%     upper decade).
%   * Analytical compatibility pre-filter (a, b, Su): a triple is rejected if
%     prefilter.r_min*a*N_max^b > 0.9*Su (then no level survives for sure: the
%     survival condition of the lowest level V_lo is r*a*N_max^b <= 0.9*Su with
%     r = max|x|/s_unit; for a narrow-band Gaussian process at m=9 one has
%     r ~= 2, so only the guaranteed dead triples are rejected). The rejected
%     triples are redrawn from the dedicated Threefry stream cfg.seeds.mat_redraw
%     (deterministically). Diagnostics: a map of the rejection share BEFORE the
%     generation (gen_mat_feasibility) and a table/figure of the actual filling
%     AFTER it (gen_mat_diagnostics).
%   * The feature CV_v0 (variation of the zero-crossing rate across blocks): a
%     multiplicative envelope A(t)>0 does not by itself move the zeros of the
%     carrier, so for rows WITHOUT frequency modulation the spread of CV_v0 is
%     the counting statistics of the blocks; the feature becomes a design
%     variable through the frequency-modulating warp of the time axis
%     (fp_time_warp). See the comment at the fp_block_stats call below and the
%     header of lib/fp_block_stats.m.
%
% KEY CONVENTIONS OF THE DATASET:
%   * The PRIMARY label (column 17) is computed with the Goodman mode
%     cfg.gen.goodman_mode ('no_benefit' - the safety contour); the ALTERNATIVE
%     label in column 33 (the other mode) is computed from THE SAME rainflow set
%     of the same realisation.
%   * A part of the processes (cfg.gen.navg_frac, deterministic in ProcessID) is
%     averaged over cfg.gen.navg_k independent realisations: the features are
%     the mean, the label is log10 of the MEAN damage; the standard deviation of
%     the label across realisations goes to the diagnostics (an estimate of the
%     label noise).
%   * The upper level V_hi is shrunk by (1-nchar_tol) so that the end value
%     Nchar >= N_min holds in a machine-reliable way; rows with
%     Nchar < N_min*(1-tol) and log10(D/T)>0 are flagged (columns 35/36) and can
%     optionally be filtered out.
%   * The inversion of q uses the 2-D probe map q_real(PSD shape, delta) (which
%     accounts for the ZMNL widening of the spectrum); at the junctions of the
%     zones the families are blended probabilistically (fp_invert_targets).
%   * A single clip Ku = cfg.clip.Ku is used for the hull and the gaps
%     (synchronously with the probe and with the K3 criterion).
%
% REPRODUCIBILITY. Master seed cfg.seeds.master; Threefry substreams:
% Substream = ProcessID (a single realisation) or navg_sub_base + (i-1)*k + r
% (averaging) - the result does NOT depend on the chunking or on the number of
% workers.
%
% OUTPUTS: the dataset table + Meta (+ optionally the full .mat), Error_Log.txt,
% the stage log, figures (PNG 300 dpi + PDF + figures_index.csv),
% results/gen_stats_<vtag>.(mat|json), diagnostic CSV tables (Goodman shift,
% label noise, rows with D/T>1, rejections).
%
% Requires: Statistics and Machine Learning Toolbox (lhsdesign, sobolset,
% skewness, kurtosis), Signal Processing (hann, rainflow), Parallel Computing
% (parfor).
% AXES OF THE LOADING DOMAIN:
%   * [CRITICAL] A log-uniform scale of the frequency axis fscale per process
%     (cfg.gen.fscale_range, the separate Threefry stream cfg.seeds.freq_fm,
%     substream = ProcessID): the training domain in nu0 covers about
%     [0.25, 161] Hz, so the field records (0.29-2.8 Hz) lie inside the domain.
%     The shape features are scale invariant and the probe calibrations stay
%     exact.
%   * [CRITICAL] Frequency-modulating warp of the time axis of branch 2
%     (fp_time_warp, the variable "machine speed"): the feature CV_v0 becomes a
%     design variable and the field range CV_v0 = 0.12-0.77 is covered; the "FM
%     only" mode (am_gain<1) closes the corner "low CV_RMS + high CV_v0". The
%     anti-aliasing guard r_cap = 0.45*fs/(2*f_hi) is mandatory.
%   * [MAJOR] The bimodal shape uses the shared primitive lib/fp_psd_bimodal
%     ("low-frequency dominant mode plus a weak high-frequency mode", with
%     kappa(sep) decreasing with the separation): the realised q reaches about
%     0.93 (tgt_q_hi=0.93), so the field values q = 0.77-0.91 lie inside the
%     domain.
%   * [MAJOR] The material pre-filter (cfg.gen.mat.prefilter.r_min) keeps the
%     share of completely "dead" processes at or below the reference value
%     cfg.gen.dead_share_warn.
%   * Table schema: 41 columns; the last three are fscale, is_FM, FM_rate_CV;
%     the downstream code reads them by name.
%% =========================================================================

%% --- Standalone start and initialisation ---------------------------------
if nargin < 1
    addpath(fullfile(fileparts(mfilename('fullpath')), 'lib'));
    cfg = pipeline_config();
    cfg.run = fp_run_init(cfg, 'gen_standalone');
end
LG = fp_log_open(cfg, 'stage2_generator');
t_stage = tic;

%% 1. Main simulation parameters (all of them come from the single configuration)
master_seed = cfg.seeds.master;
rng(master_seed, 'twister');

N_samples = cfg.gen.N_samples;      % number of PROCESSES (each gives 2 branches x 30 levels)
fs        = cfg.signal.fs;          % [MINOR] sampling rate (Hz)
T_total   = cfg.signal.T_total;     % [CRITICAL] duration (s) - synchronous with the probe

n_scale_levels = cfg.gen.n_scale_levels;
PF_nominal     = cfg.gen.PF_nominal;
scale_lo_frac  = cfg.gen.scale_lo_frac;

target_life_mode = cfg.gen.target_life_mode;
N_min = cfg.gen.N_min;  N_max = cfg.gen.N_max;
target_floor = cfg.gen.target_floor;

chunk_size      = cfg.gen.chunk_size;
export_full_mat = cfg.gen.export_full_mat;
mat_row_limit   = cfg.gen.mat_row_limit;
% The dataset is published as a single Parquet file. During the generation the
% chunks are appended to a working CSV (a streaming buffer that survives a crash
% and keeps the memory bounded); at the end of the stage the buffer is converted
% into Parquet and deleted.
data_name = fullfile(cfg.paths.data, cfg.files.dataset);
work_csv  = fullfile(cfg.paths.data, [cfg.files.dataset '.part.csv']);
meta_name = fullfile(cfg.paths.data, cfg.files.meta);
mat_name  = fullfile(cfg.paths.data, cfg.files.mat_full);
err_name  = fullfile(cfg.paths.data, cfg.files.errlog);

% --- Goodman convention (primary/alternative labels) [CRITICAL] -----------
goodman_mode = cfg.gen.goodman_mode;          % primary label (column 17)
write_alt    = cfg.gen.goodman_write_alt;     % alternative label (column 33)
if strcmp(goodman_mode, 'no_benefit'), goodman_alt = 'full_benefit'; else, goodman_alt = 'no_benefit'; end
cycle_N_floor_mode = cfg.gen.cycle_N_floor_mode;
N_floor_cycle      = cfg.gen.N_floor_cycle;
psd_method    = cfg.gen.psd_method;
welch_nseg    = cfg.gen.welch_nseg;
welch_overlap = cfg.gen.welch_overlap;
dc_nyquist_full_variance = cfg.gen.dc_nyquist_full_variance;

% --- Sampling scheme / boundary conventions --------------------------------
run_densification = cfg.gen.densify;
densify_rounds    = cfg.gen.densify_rounds;
densify_frac      = cfg.gen.densify_frac;
tgt_q_lo  = cfg.gen.tgt_q_lo;   tgt_q_hi  = cfg.gen.tgt_q_hi;
tgt_Sk_hi = cfg.gen.tgt_Sk_hi;
tgt_Ku_lo = cfg.gen.tgt_Ku_lo;  tgt_Ku_hi = cfg.gen.tgt_Ku_hi;
tgt_CV_hi = cfg.gen.tgt_CV_hi;
Ku_marg_floor = cfg.gen.Ku_marg_floor;  Ku_marg_ceil = cfg.gen.Ku_marg_ceil;
KuClip     = cfg.clip.Ku;               % single clip of Ku (hull/gaps/K3)
nchar_tol  = cfg.gen.nchar_tol;
vhi_shrink = cfg.gen.vhi_shrink;
filter_over_unit = cfg.gen.filter_over_unit;
wtolSk = cfg.gen.wint_tol_Sk;  wtolKu = cfg.gen.wint_tol_Ku;

% --- Averaging of k realisations (estimation/suppression of the label noise)
navg_enable   = cfg.gen.navg_enable;
navg_k        = cfg.gen.navg_k;
navg_every    = max(round(1/max(cfg.gen.navg_frac, eps)), 1);   % every navg_every-th ProcessID
navg_sub_base = cfg.seeds.navg_sub_base;

% --- Scale of the frequency axis and the frequency-modulating warp ----------
% The randomness of the scale and of the warp comes from a SEPARATE Threefry
% stream (cfg.seeds.freq_fm) with substream = ProcessID: deterministic and
% independent of the synthesis stream.
fscale_lg = log10(cfg.gen.fscale_range);         % log-uniform fscale
FMC = cfg.gen.fm;                                % share, only_share, gain, depth,
seed_freq_fm = cfg.seeds.freq_fm;                % rate_lo/hi, oversample
dead_share_warn = cfg.gen.dead_share_warn;       % warning threshold for dead processes

% Time and frequency dimensions
N_time = T_total * fs;
N_time = N_time + mod(N_time, 2);
freq_vec = (0:(N_time/2))' * (fs/N_time);

fp_log(LG, 'info', 'GENERATOR %s: inverse sampling in the target space {q,Sk,Ku,CV_RMS}', cfg.version.generator);
fp_log(LG, 'info', 'Processes: %d | branches x levels: 2x%d | T=%d s fs=%d Hz samples=%d', ...
       N_samples, n_scale_levels, T_total, fs, N_time);
fp_log(LG, 'info', 'Goodman: primary label (column 17) = %s; alternative (column 33) = %s (write_alt=%d)', ...
       goodman_mode, goodman_alt, write_alt);
fp_log(LG, 'info', 'Averaging of realisations: enable=%d, every %d-th process, k=%d, substreams from %g', ...
       navg_enable, navg_every, navg_k, navg_sub_base);
fp_log(LG, 'info', 'Boundary conventions: vhi_shrink=%d, nchar_tol=%.1e, filter_over_unit=%d, clip Ku=%g', ...
       vhi_shrink, nchar_tol, filter_over_unit, KuClip);

%% 1c. LOADING OF THE CALIBRATION MAPS (probe) + FALLBACK
% Inversion maps: target -> generator control. If the probe was not run, the
% built-in approximations are used. For a production run stage 1 MUST be
% executed: it measures CV_RMS on THE SAME adaptive blocks at T=300 and provides
% the 2-D map q(shape, delta).
[CAL, cal_src, MAPS_probe] = fp_load_calibrations(cfg);
if strcmp(cal_src, 'maps')
    fp_log(LG, 'info', 'The inversion calibrations were loaded from %s (probe).', cfg.files.maps);
    if isfield(CAL, 'q2d')
        fp_log(LG, 'info', 'The 2-D map q(shape, delta) was found: delta nodes=%d, rho nodes=%d, separation nodes=%d.', ...
               numel(CAL.q2d.delta_grid), numel(CAL.q2d.rho_grid), numel(CAL.q2d.sep_grid));
    else
        fp_log(LG, 'warn', 'The probe maps contain NO q2d field - the inversion of q is one-dimensional (delta not accounted for).');
    end
else
    fp_log(LG, 'warn', ['%s not found - the built-in approximations of the inversion are used. ' ...
                        'For a production run execute stage 1 (the probe).'], cfg.files.maps);
end

%% 2. PLANNER: Sobol sampling in the TARGET space + inversion
% For each process: (1) a Sobol point in the target box {q, Sk, Ku_glob, CV}
% plus a family selection coordinate; (2) inversion of the axes into the
% generator controls through CAL (fp_invert_targets: blending of the families at
% the junctions using the client stream u6/u7, 2-D inversion of q when the map
% is available). Unachievable targets are projected onto the boundary.

% --- Material (Su,a,b): the single source cfg.gen.mat [CRITICAL] -----------
% The LHS stratification uses the current global stream; the log-uniform
% sampling of a and the compatibility pre-filter with the redrawing of the
% rejected triples from the dedicated Threefry stream cfg.seeds.mat_redraw are
% implemented in local_sample_material.
[Su_vals, a_vals, b_vals, MATST] = local_sample_material(N_samples, cfg.gen.mat, N_max, cfg.seeds.mat_redraw, 0);
fp_log(LG, 'info', 'Material: Su=[%g,%g] MPa, a=[%g,%g] MPa (log sampling=%d), b=[%g,%g] - the single source cfg.gen.mat', ...
       cfg.gen.mat.Su_range(1), cfg.gen.mat.Su_range(2), cfg.gen.mat.a_range(1), cfg.gen.mat.a_range(2), ...
       cfg.gen.mat.a_log_sampling, cfg.gen.mat.b_range(1), cfg.gen.mat.b_range(2));
fp_log(LG, 'info', 'Pre-filter (r_min=%.2f): rejected at the first draw %.2f%%; redraw iterations %d; forced projections of a: %d', ...
       cfg.gen.mat.prefilter.r_min, 100*MATST.rej_share_initial, MATST.n_iter, MATST.n_forced);

% --- Material feasibility map BEFORE the generation (diagnostics) ----------
local_plot_mat_feasibility(cfg, N_max, LG);

% --- Sobol grid in the target space of the shape [MAJOR] -------------------
% 5 dimensions: [q_tgt, Sk_tgt, Ku_glob_tgt, CV_tgt, env_family_pick].
Sob = sobolset(5, 'Skip', 1e3, 'Leap', 1e2);
Sob = scramble(Sob, 'MatousekAffineOwen');
Utgt = net(Sob, N_samples);

q_target       = tgt_q_lo  + Utgt(:,1) * (tgt_q_hi  - tgt_q_lo);
Sk_target      = -tgt_Sk_hi + Utgt(:,2) * (2*tgt_Sk_hi);
Ku_glob_target = tgt_Ku_lo + Utgt(:,3) * (tgt_Ku_hi - tgt_Ku_lo);
CV_target      = Utgt(:,4) * tgt_CV_hi;                 % target CV_RMS of branch 2
u5_env         = Utgt(:,5);                             % Sobol coordinate for the family selection

% --- Client stream of the probabilistic blending (u6, u7, u_beta) [MAJOR] --
% A separate Threefry stream (cfg.seeds.blend): the Sobol grid stays
% 5-dimensional, while the family membership decisions inside the transition
% zones are determined by the seed.
rs_blend = RandStream('Threefry', 'Seed', cfg.seeds.blend);
Ublend = rand(rs_blend, N_samples, 3);

P_inv = struct('Kmf', Ku_marg_floor, 'Kmc', Ku_marg_ceil, ...
               'class2_Sk_max', cfg.gen.class2_Sk_max, 'class2_Ku_max', cfg.gen.class2_Ku_max, ...
               'blend_q_band', cfg.gen.blend_q_band, 'blend_cv_band', cfg.gen.blend_cv_band, ...
               'colored_every', cfg.gen.colored_every, ...
               'use_q2d', cfg.gen.use_q2d && isfield(CAL, 'q2d'));
plan = fp_invert_targets(q_target, Sk_target, Ku_glob_target, CV_target, u5_env, ...
                         Ublend(:,1), Ublend(:,2), Ublend(:,3), CAL, P_inv);
env_family = plan.env_family;   % 1=linear 2=switching 3=burst 4=gap (CV dependent)

% Names of the classes and families (the codes at the end of the arrays keep the
% backward compatibility of the coding)
class_names = {'Gaussian', 'Winterstein', 'Lognormal-ICDF', 'Sinh-Arcsinh'};   % [CRITICAL] the order of ClassCode is fixed (the downstream code depends on the codes)
spec_names = {'Rectangular','Two rectangular bands','Narrow rectangular', ...
              'Single-peak Gaussian','Two-peak Gaussian','Two decreasing triangular', ...
              'Narrow triangular peaks','Two increasing triangular','Decreasing + increasing triangular', ...
              'Exponential','Two increasing curves','U-shaped', ...
              'Parametric single peak','Parametric bimodal','Coloured noise 1/f^beta'};
env_names = {'None (stationary)','Exponential','Damped oscillations','Linear trend', ...
             'Low-frequency random envelope','Switching (abrupt variance change)', ...
             'Linear decay (calibrated)','Wide switching','Bursts','Gap'};

speccode_of_family = [13 14 15];    % plan.psd_family -> SpecCode (column 6)
envcode_of_family  = [6 7 8 9];     % env_family (1..4) -> EnvCode (column 19)

% Column names of the table (the groups are commented line by line below).
% [CRITICAL] the downstream scripts read the features BY NAME.
csv_var_names = {'ProcessID','Su','a','b','ClassCode','SpecCode','Scale_RMS', ...
    'gamma_spec','q','nu0','Sk','Ku','CV_RMS','I_max','CV_v0','E_TC', ...
    'Target_log_D_T','Is_Stationary','EnvCode','Env_P1','Env_P2', ...
    'RMS_realized','is_floored','nu0_count','CF_eq', ...
    'q_target','Ku_marg_target','Sk_target','CV_RMS_target', ...      % 26..29 plan of the shape
    'psd_family_code','env_family_code','chi4_realized', ...          % 30..32 families / intermittency
    'Target_log_D_T_alt','Compr_Damage_Share', ...                    % 33..34 alternative Goodman / share of compressive damage
    'is_over_unit','is_Nchar_below','n_avg','T_record_s', ...          % 35..38 boundary flags / averaging / duration
    'fscale','is_FM','FM_rate_CV'};                                    % 39..41 frequency axis scale / warp
N_COLS = numel(csv_var_names);   % = 41

% Diagnostics of the first-pass plan
fp_log(LG, 'info', 'Sampling plan (first pass):');
for cc = 1:4, fp_log(LG, 'info', '   class %d (%s): %d processes', cc, class_names{cc}, sum(plan.zmnl_class==cc)); end
for ff = 1:3, fp_log(LG, 'info', '   PSD family %d: %d', ff, sum(plan.psd_family==ff)); end
for ee = 1:4, fp_log(LG, 'info', '   envelope %d: %d', ee, sum(env_family==ee)); end
in_qband = (q_target >= cfg.gen.blend_q_band(1)) & (q_target <= cfg.gen.blend_q_band(2));
fp_log(LG, 'info', '   inside the transition q band [%.2f,%.2f]: %d targets, of which bimodal %.1f%% (blending is active)', ...
       cfg.gen.blend_q_band, sum(in_qband), 100*mean(plan.psd_family(in_qband)==2));

%% 3. Parallel loop over the chunks (streaming write) - the computational core
if exist(work_csv, 'file'),  delete(work_csv);  end
if exist(data_name, 'file'), delete(data_name); end
if exist(err_name, 'file'), delete(err_name); end
diag_all  = [];
plot_data_global = cell(N_samples, 1);
all_errors = {};
total_rows = 0;
first_write = true;

% Client-side diagnostic accumulators (compact, single precision)
acc_gshift = {};   % [ClassCode, Goodman label shift no_benefit-full_benefit, decades]
acc_over   = {};   % rows with log10(D/T)>0: [pid cls spec V Ku CF_eq Target]
acc_noise  = {};   % [pid cls kavg std(log10 D/T) across realisations]
acc_t17    = [];   % sample of the primary target for the histogram (every 10th row)
acc_nchar  = [];   % sample of N_char of the surviving levels (every 10th row, capped at 3e5)
mat_planned = [];  % [Su a b] of all planned processes over the passes (marginals)

% Passes: the first one is the Sobol grid; passes 2..K resample the
% underfilled ACHIEVABLE cells according to the realised cloud (a static
% optimisation of the input).
num_passes = 1 + run_densification*densify_rounds;
procID_base = 0;
w_Su=Su_vals; w_a=a_vals; w_b=b_vals; w_plan=plan; w_env=env_family;
w_qT=q_target; w_SkT=Sk_target; w_CVt=CV_target;

fp_log(LG, 'info', ['fscale is log-uniform in [%.3g, %.3g] (the field nu0 of 0.3-3 Hz is covered); ' ...
       'the warp of branch 2: p=%.2f (of which FM only p=%.2f), rate=[%.2f, %.2f], oversample=%d.'], ...
       cfg.gen.fscale_range(1), cfg.gen.fscale_range(2), FMC.share, FMC.only_share, FMC.rate_lo, FMC.rate_hi, FMC.oversample);
fp_log(LG, 'info', 'Start of the parallel processing (parfor over the chunks, passes: %d)...', num_passes);
t_gen = tic;
for pass = 1:num_passes
    if pass > 1
        Ndens = max(round(densify_frac*N_samples), chunk_size);
        [w_Su,w_a,w_b,w_plan,w_env,w_qT,w_SkT,w_CVt,MATSTd] = local_build_densify_plan( ...
            diag_all, Ndens, CAL, P_inv, ...
            tgt_q_lo,tgt_q_hi,tgt_Sk_hi,tgt_Ku_lo,tgt_Ku_hi,tgt_CV_hi, master_seed+pass, ...
            cfg.gen.mat, N_max, cfg.seeds.mat_redraw, pass);
        fp_log(LG, 'info', '  [densification %d] processes: %d | material pre-filter: rejected %.2f%%, iterations %d, forced %d', ...
               pass-1, numel(w_Su), 100*MATSTd.rej_share_initial, MATSTd.n_iter, MATSTd.n_forced);
    end
    if ~isempty(w_Su)
        mat_planned = [mat_planned; [w_Su(:), w_a(:), w_b(:)]]; %#ok<AGROW>  % marginals of the plan
    end
    N_work = numel(w_Su);
    n_chunks = ceil(N_work / chunk_size);
    if pass == 1
        [~, fidx] = unique(w_plan.psd_family);
        is_plot_idx = false(N_work,1); is_plot_idx(fidx) = true;
    else
        is_plot_idx = false(N_work,1);   % the illustrative figures use the first pass only
    end
  for c = 1:n_chunks
    lo = (c-1)*chunk_size + 1; hi = min(c*chunk_size, N_work);
    ids = (lo:hi)'; nC = numel(ids);

    % Slices of the material and of the PLAN for the chunk (from the working arrays of the current pass)
    Su_c=w_Su(ids); a_c=w_a(ids); b_c=w_b(ids);
    fam_c=w_plan.psd_family(ids); pparam_c=w_plan.psd_param(ids);
    cls_c=w_plan.zmnl_class(ids); dsa_c=w_plan.delta_sas(ids); eps_c=w_plan.eps_sas(ids);
    Skcl_c=w_plan.Sk_class(ids); Kum_c=w_plan.Ku_marg_target(ids);
    envf_c=w_env(ids); envd_c=w_plan.env_depth(ids);
    qT_c=w_qT(ids); SkT_c=w_SkT(ids); CVt_c=w_CVt(ids);
    speccode_c = speccode_of_family(fam_c); envcode_c = envcode_of_family(envf_c);
    plot_c=is_plot_idx(ids);

    chunk_results=cell(nC,1); chunk_plot=cell(nC,1); chunk_diag=cell(nC,1); error_cell=cell(nC,1);

    parfor jj = 1:nC
        i = procID_base + ids(jj);   % globally unique ProcessID (offset of the pass)

        % Number of realisations of the process: deterministic in ProcessID (it
        % does not depend on the chunks or on the workers). kavg==1 is the main
        % path; kavg>1 means averaging.
        if navg_enable && mod(i, navg_every) == 0, kavg = navg_k; else, kavg = 1; end

        chunk_results{jj} = zeros(0, N_COLS);
        chunk_plot{jj} = []; error_cell{jj} = '';
        chunk_diag{jj} = [i, Su_c(jj), NaN, 0, 0, 0, 0, NaN, NaN, NaN, NaN, 0, 0, 0, a_c(jj), ...
                          NaN, NaN, NaN, NaN, NaN, NaN, NaN, NaN, cls_c(jj), kavg, NaN, NaN, 0];  % diagnostics: 27=fscale 28=fm

        % --- Scale of the frequency axis and the FM plan per ProcessID --------
        % A separate stream means that drawing these axes does NOT shift the
        % draws of the synthesis.
        rs_ff = RandStream('Threefry', 'Seed', seed_freq_fm); rs_ff.Substream = i;
        u_ff = rand(rs_ff, 7, 1);
        fscale_i = 10.^(fscale_lg(1) + u_ff(1)*(fscale_lg(2) - fscale_lg(1)));
        fm_i = struct('on', u_ff(2) < FMC.share, ...
                      'g',  FMC.gain(1) + u_ff(3)*(FMC.gain(2) - FMC.gain(1)), ...
                      'envf', 1 + min(floor(u_ff(4)*4), 3), ...
                      'envd', FMC.depth(1) + u_ff(5)*(FMC.depth(2) - FMC.depth(1)), ...
                      'am_gain', 1, 'rate_lo', FMC.rate_lo, 'rate_hi', FMC.rate_hi, ...
                      'oversample', FMC.oversample);
        if fm_i.on && (u_ff(6) < FMC.only_share)
            fm_i.am_gain = 0.05 + 0.35*u_ff(7);   % "FM only": the amplitude envelope is damped
        end

        % --- Realisations of the process (Threefry substreams) ---------------
        reals = cell(kavg, 1); fail = false;
        for r = 1:kavg
            rs = RandStream('Threefry', 'Seed', master_seed);
            if kavg == 1
                rs.Substream = i;                                  % single realisation: substream = ProcessID
            else
                rs.Substream = navg_sub_base + (i-1)*navg_k + r;   % dedicated zone of substreams
            end
            RandStream.setGlobalStream(rs);
            [err_r, rc_r, out_r] = local_realize(i, fam_c(jj), pparam_c(jj), cls_c(jj), ...
                dsa_c(jj), eps_c(jj), Skcl_c(jj), Kum_c(jj), SkT_c(jj), envf_c(jj), envd_c(jj), envcode_c(jj), ...
                plot_c(jj) && (r == 1), freq_vec, fs, N_time, T_total, dc_nyquist_full_variance, ...
                psd_method, welch_nseg, welch_overlap, b_c(jj), wtolSk, wtolKu, fscale_i, fm_i);
            if ~isempty(err_r)
                if kavg > 1, err_r = sprintf('%s (realisation %d/%d)', err_r, r, kavg); end
                error_cell{jj} = err_r; fail = true;
                if rc_r == 3
                    chunk_diag{jj} = [i, Su_c(jj), out_r.parseval, 0,0,0,0, out_r.Sk_target_used, out_r.base_Sk, ...
                                      NaN, NaN, 0,0,3, a_c(jj), out_r.base_Ku, NaN,NaN,NaN,NaN, NaN,NaN,NaN, cls_c(jj), kavg, NaN, fscale_i, 0];
                else
                    chunk_diag{jj}(14) = rc_r;
                end
                break;
            end
            reals{r} = out_r;
        end
        if fail, continue; end
        out1 = reals{1};
        if plot_c(jj), chunk_plot{jj} = out1.plotdata; end

        % --- Assembly of the features/labels: averaging over the realisations --
        % (kavg==1 is identical to a single realisation)
        chi4_mean = 0; for r = 1:kavg, chi4_mean = chi4_mean + reals{r}.chi4_realized; end
        chi4_mean = chi4_mean / kavg;
        % FM diagnostics of the row: the decision is per process, but its
        % application may differ between realisations (the anti-aliasing r_cap
        % depends on the drawn fc); the row flag means "applied in the majority
        % of the realisations" and the CV is the mean.
        fm_app_v = zeros(kavg,1); fm_cv_v = zeros(kavg,1);
        for r = 1:kavg, fm_app_v(r) = reals{r}.fm_applied; fm_cv_v(r) = reals{r}.fm_rate_cv; end
        fm_app_row = double(mean(fm_app_v) >= 0.5);
        fm_cv_row  = mean(fm_cv_v);

        local_results = zeros(n_scale_levels*2, N_COLS);
        valid_count = 0; n_surv = [0,0]; n_floored_proc = 0;
        gamma_stat = NaN; q_stat = NaN; Ku_stat = NaN; CV_nonstat = NaN;
        n_pos_proc = 0; n_lowN_proc = 0;
        comp_cyc_num=0; comp_cyc_den=0; comp_dmg_num=0; comp_dmg_den=0;
        top1_share = NaN; top2_share = NaN;
        noise_lvls = zeros(0,1);   % std of log10(D/T) across the realisations (all levels/branches)

        is_stat_flags   = [1, 0];
        envcode_flags   = [0, envcode_c(jj)];       % branch 1 is stationary -> code 0
        CVtarget_flags  = [0, CVt_c(jj)];           % target CV_RMS of the branch
        envfam_flags    = [0, envf_c(jj)];          % code of the envelope family (0 = none)
        chi4_flags      = [1, chi4_mean];           % intermittency (1 for the stationary branch)

        for sig_idx = 1:2
            % Branch features: the mean over the realisations
            gb = reals{1}.br(sig_idx);
            if kavg > 1
                for r = 2:kavg, gb(r) = reals{r}.br(sig_idx); end %#ok<AGROW>
            end
            actual_Sk  = mean([gb.actual_Sk]);   actual_Ku   = mean([gb.actual_Ku]);
            gamma_spec = mean([gb.gamma_spec]);  q_vanmarcke = mean([gb.q_vanmarcke]);
            nu0_spec   = mean([gb.nu0_spec]);    CV_RMS      = mean([gb.CV_RMS]);
            I_max      = mean([gb.I_max]);       CV_v0       = mean([gb.CV_v0]);
            E_TC       = mean([gb.E_TC]);        nu0_count   = mean([gb.nu0_count]);
            CF_eq      = mean([gb.CF_eq]);       std_sig     = mean([gb.std_sig]);
            s_unit     = mean([gb.s_unit]);
            maxabs_worst = max([gb.max_abs]);    % conservative yield check: valid in ALL realisations
            for r = 1:kavg
                comp_cyc_num = comp_cyc_num + sum(gb(r).Count(gb(r).Mean < 0));
                comp_cyc_den = comp_cyc_den + sum(gb(r).Count);
            end
            if sig_idx == 1
                gamma_stat=gamma_spec; q_stat=q_vanmarcke; Ku_stat=actual_Ku;
            else
                CV_nonstat = CV_RMS;
            end

            % The level grid starts from the AVERAGED unit Miner amplitude; the
            % upper level is shrunk by (1-nchar_tol), which guarantees the end
            % value Nchar >= N_min.
            V_lo = a_c(jj)*N_max^(b_c(jj))/s_unit;
            V_hi = a_c(jj)*N_min^(b_c(jj))/s_unit;
            if ~strcmp(target_life_mode, 'highcycle')
                V_hi = (0.9/PF_nominal)*Su_c(jj); V_lo = scale_lo_frac*Su_c(jj);
            elseif vhi_shrink
                V_hi = V_hi * (1 - nchar_tol);
            end
            V_scale_vec = logspace(log10(V_lo), log10(V_hi), n_scale_levels)';

            for j = 1:n_scale_levels
                V_scale = V_scale_vec(j);
                if (maxabs_worst*V_scale) > 0.9*Su_c(jj), continue; end
                D_pri = zeros(kavg,1); D_alt = zeros(kavg,1); cshare_num = 0;
                for r = 1:kavg
                    Gp = fp_goodman_damage(gb(r).Count, gb(r).Range, gb(r).Mean, V_scale, ...
                                           Su_c(jj), a_c(jj), b_c(jj), goodman_mode, ...
                                           cycle_N_floor_mode, N_floor_cycle);
                    D_pri(r) = Gp.Damage;
                    cshare_num = cshare_num + sum(Gp.dmg_i(Gp.Sm_valid < 0));
                    if r == 1 && Gp.Damage > 0 && ~isempty(Gp.dmg_i)
                        d2 = maxk(Gp.dmg_i, min(2, numel(Gp.dmg_i))); top1_share = d2(1)/Gp.Damage;
                        if numel(d2) >= 2, top2_share = (d2(1)+d2(2))/Gp.Damage; else, top2_share = top1_share; end
                    end
                    if write_alt
                        Ga = fp_goodman_damage(gb(r).Count, gb(r).Range, gb(r).Mean, V_scale, ...
                                               Su_c(jj), a_c(jj), b_c(jj), goodman_alt, ...
                                               cycle_N_floor_mode, N_floor_cycle);
                        D_alt(r) = Ga.Damage;
                    end
                end
                comp_dmg_num = comp_dmg_num + cshare_num;
                comp_dmg_den = comp_dmg_den + sum(D_pri);

                Damage_raw = mean(D_pri)/T_total;               % the label is log10 of the MEAN damage
                is_fl = double(Damage_raw < target_floor);
                Target_log = log10(max(Damage_raw, target_floor));
                if write_alt
                    Target_alt = log10(max(mean(D_alt)/T_total, target_floor));
                else
                    Target_alt = NaN;
                end
                if sum(D_pri) > 0, compr_row = cshare_num/sum(D_pri); else, compr_row = NaN; end
                if kavg > 1
                    noise_lvls(end+1,1) = std(log10(max(D_pri/T_total, target_floor))); %#ok<AGROW>
                end
                N_char_row = (V_scale*s_unit/a_c(jj))^(1/b_c(jj));
                flag_over  = double(Target_log > 0);
                flag_nchar = double(N_char_row < N_min*(1 - nchar_tol));
                n_pos_proc  = n_pos_proc + flag_over;
                n_lowN_proc = n_lowN_proc + flag_nchar;
                if filter_over_unit && flag_over > 0, continue; end
                RMS_realized = V_scale*std_sig;

                valid_count = valid_count+1; n_surv(sig_idx) = n_surv(sig_idx)+1;
                n_floored_proc = n_floored_proc + is_fl;
                % [CRITICAL] the row is assembled strictly in the order of csv_var_names (41 columns).
                local_results(valid_count,:) = [i, Su_c(jj), a_c(jj), b_c(jj), ...
                    cls_c(jj), speccode_c(jj), V_scale, gamma_spec, q_vanmarcke, nu0_spec, ...
                    actual_Sk, actual_Ku, CV_RMS, I_max, CV_v0, E_TC, Target_log, ...
                    is_stat_flags(sig_idx), envcode_flags(sig_idx), envd_c(jj)*(1-is_stat_flags(sig_idx)), 0, ...
                    RMS_realized, is_fl, nu0_count, CF_eq, ...
                    qT_c(jj), Kum_c(jj), SkT_c(jj), CVtarget_flags(sig_idx), ...
                    fam_c(jj), envfam_flags(sig_idx), chi4_flags(sig_idx), ...
                    Target_alt, compr_row, flag_over, flag_nchar, kavg, T_total, ...
                    fscale_i, fm_app_row*(1-is_stat_flags(sig_idx)), fm_cv_row*(1-is_stat_flags(sig_idx))];  % 39..41 fscale/FM
            end
        end

        if valid_count > 0
            chunk_results{jj} = local_results(1:valid_count, :);
        else
            error_cell{jj} = sprintf('Process %d: All scales failed yield filter.', i);
        end
        reject_code = 4*(valid_count==0);
        if comp_cyc_den>0, frac_comp_cyc=comp_cyc_num/comp_cyc_den; else, frac_comp_cyc=NaN; end
        if comp_dmg_den>0, frac_comp_dmg=comp_dmg_num/comp_dmg_den; else, frac_comp_dmg=NaN; end
        if isempty(noise_lvls), noise_mean = NaN; else, noise_mean = mean(noise_lvls); end
        chunk_diag{jj} = [i, Su_c(jj), out1.parseval, n_surv(1), n_surv(2), ...
                          n_floored_proc, valid_count, out1.Sk_target_used, out1.base_Sk, ...
                          gamma_stat, q_stat, n_pos_proc, n_lowN_proc, reject_code, a_c(jj), ...
                          out1.base_Ku, frac_comp_cyc, frac_comp_dmg, top1_share, top2_share, ...
                          q_stat, Ku_stat, CV_nonstat, cls_c(jj), kavg, noise_mean, fscale_i, fm_app_row];
    end

    % --- Writing of the chunk (streaming) + the client accumulators ----------
    Mc = vertcat(chunk_results{:});
    if ~isempty(Mc)
        Tc = array2table(Mc, 'VariableNames', csv_var_names);
        if first_write, writetable(Tc, work_csv); first_write=false;
        else, writetable(Tc, work_csv, 'WriteMode','append'); end
        total_rows = total_rows + size(Mc,1);
        if write_alt
            if strcmp(goodman_mode, 'no_benefit'), dgs = Mc(:,17) - Mc(:,33);
            else,                                   dgs = Mc(:,33) - Mc(:,17); end
            acc_gshift{end+1} = single([Mc(:,5), dgs]); %#ok<AGROW>
        end
        sel_ou = Mc(:,35) == 1;
        if any(sel_ou), acc_over{end+1} = single(Mc(sel_ou, [1 5 6 7 12 25 17])); end %#ok<AGROW>
        if numel(acc_t17) < 3e5
            acc_t17 = [acc_t17; Mc(1:10:end, 17)]; %#ok<AGROW>
        end
        if numel(acc_nchar) < 3e5
            % Diagnostics: the N_char of a surviving level is reconstructed from
            % the row as (CF_eq*RMS_realized/a)^(1/b): CF_eq=s_unit/std,
            % RMS_realized=V*std => CF_eq*RMS_realized = V*s_unit, the amplitude
            % equivalent of the level.
            nch = (Mc(1:10:end,25) .* Mc(1:10:end,22) ./ Mc(1:10:end,3)) .^ (1 ./ Mc(1:10:end,4));
            acc_nchar = [acc_nchar; nch(isfinite(nch) & nch > 0)]; %#ok<AGROW>
        end
    end
    dg = vertcat(chunk_diag{:});
    diag_all = [diag_all; dg]; %#ok<AGROW>
    nz = (dg(:,25) > 1) & (dg(:,14) == 0) & isfinite(dg(:,26));
    if any(nz), acc_noise{end+1} = dg(nz, [1 24 25 26]); end %#ok<AGROW>
    if pass == 1, plot_data_global(ids) = chunk_plot; end   % the figures use the first pass only
    ec = error_cell(~cellfun('isempty', error_cell)); all_errors = [all_errors; ec(:)]; %#ok<AGROW>
    fp_log(LG, 'info', '  [pass %d] chunk %d/%d done (%d..%d) | rows in total: %d', pass, c, n_chunks, ...
           procID_base+lo, procID_base+hi, total_rows);
  end   % for c (chunks)
  procID_base = procID_base + N_work;
end   % for pass
gen_time = toc(t_gen);
fp_log(LG, 'info', 'Generation finished in %.1f s (passes: %d). Valid rows: %d', gen_time, num_passes, total_rows);

%% 4. Metadata + (optionally) the full .mat
% [CRITICAL] Meta: the basic fields (read by the downstream scripts) plus the
% conventions of the dataset (Goodman modes, Ku clip, averaging scheme, source
% of the calibrations, complete snapshot of the configuration) - a
% self-documenting dataset.
schema_version    = cfg.version.csv_schema;
generator_version = cfg.version.generator;
goodman_alt_mode  = goodman_alt;
goodman_write_alt = write_alt;
ku_clip           = KuClip;
navg = struct('enable', navg_enable, 'every', navg_every, 'k', navg_k, 'sub_base', navg_sub_base);
cal_source   = cal_src;
cfg_snapshot = cfg;
fscale_range = cfg.gen.fscale_range;      % explicit Meta fields (self-documentation)
fm_cfg       = FMC;                       % configuration of the warp goes into Meta
save(meta_name, 'class_names', 'spec_names', 'env_names', 'csv_var_names', ...
     'target_floor', 'fs', 'T_total', 'N_COLS', ...
     'schema_version', 'generator_version', 'goodman_mode', 'goodman_alt_mode', ...
     'goodman_write_alt', 'ku_clip', 'nchar_tol', 'vhi_shrink', 'filter_over_unit', ...
     'navg', 'cal_source', 'cfg_snapshot', 'fscale_range', 'fm_cfg');
fp_log(LG, 'info', 'Metadata saved: %s', meta_name);

% --- Export of the dataset: working CSV buffer -> Parquet -------------------
% The numeric matrix is read back once and serves both exports: the published
% Parquet table (41 columns, the schema of csv_var_names) and, optionally, the
% full .mat with the categorical names.
M = [];
if total_rows > 0
    M = readmatrix(work_csv, 'NumHeaderLines', 1);
    parquetwrite(data_name, array2table(M, 'VariableNames', csv_var_names));
    di = dir(data_name);
    fp_log(LG, 'info', 'Dataset saved: %s (%d rows, %.1f MB)', data_name, total_rows, di.bytes/2^20);
    delete(work_csv);
else
    fp_log(LG, 'warn', 'No valid rows were generated - the dataset file was not written.');
end

if export_full_mat && total_rows > 0 && total_rows <= mat_row_limit
    Dataset = local_build_dataset_table(M, class_names, spec_names, env_names);
    save(mat_name, 'Dataset', '-v7.3');
    fp_log(LG, 'info', 'The full Dataset (%d rows) was saved: %s', height(Dataset), mat_name);
else
    if exist(mat_name, 'file'), delete(mat_name); end
    fp_log(LG, 'info', ['The full .mat was NOT saved (rows %d, limit %d, export=%d). ' ...
                        'The downstream stages read the Parquet table and Meta.'], total_rows, mat_row_limit, export_full_mat);
end
clear M;

if ~isempty(all_errors)
    fileID = fopen(err_name, 'w');
    for e = 1:numel(all_errors), fprintf(fileID, '%s\n', all_errors{e}); end
    fclose(fileID);
    fp_log(LG, 'warn', 'Error report: %s (%d problems)', err_name, numel(all_errors));
end
% Structured rejection table (a machine-readable copy of the error log)
rej = diag_all(diag_all(:,14) > 0, :);
if ~isempty(rej)
    Trej = array2table(rej(:, [1 2 15 24 14 8 9 16 25]), 'VariableNames', ...
        {'ProcessID','Su','a','ClassCode','reject_code','Sk_target_used','base_Sk','base_Ku','n_avg'});
    writetable(Trej, local_res_csv(cfg, 'gen_rejects'));
end

%% 5. DIAGNOSTICS (acceptance checks + coverage + quality contours)
fp_log(LG, 'info', '================ GENERATOR DIAGNOSTICS %s ================', cfg.version.generator);
S = struct(); S.version = cfg.version.generator; S.seeds = cfg.seeds;
S.total_rows = total_rows; S.num_passes = num_passes; S.gen_time_s = gen_time;
S.cal_source = cal_src; S.goodman_mode = goodman_mode; S.goodman_alt = goodman_alt;

% (a) Parseval
pr = diag_all(:,3); pr = pr(~isnan(pr));
if ~isempty(pr)
    fp_log(LG, 'info', 'Parseval var(g)/m0: mean=%.5f  min=%.5f  max=%.5f  (N=%d)', ...
           mean(pr), min(pr), max(pr), numel(pr));
    S.parseval = struct('mean', mean(pr), 'min', min(pr), 'max', max(pr), 'N', numel(pr));
    assert(abs(mean(pr) - 1) < 0.02, 'The mean Parseval ratio is outside the tolerance.');
end

% (b) Floor of the target
nfl = sum(diag_all(:,6)); nrw = sum(diag_all(:,7));
fp_log(LG, 'info', 'Share of rows clamped by the floor (10^%d): %.4f  (%d of %d)', ...
       round(log10(target_floor)), nfl/max(nrw,1), nfl, nrw);
S.floored = struct('n', nfl, 'share', nfl/max(nrw,1));

% (b1) Physical soundness of the target (limits of the life range)
fp_log(LG, 'info', 'Target life regime: %s  [N_min=%.0e, N_max=%.0e]', target_life_mode, N_min, N_max);
n_pos_tot = sum(diag_all(:,12)); n_lowN_tot = sum(diag_all(:,13));
fp_log(LG, 'info', 'Share of rows with log10(D/T) > 0 (flag in column 35%s): %.6f  (%d of %d)', ...
       local_tern(filter_over_unit, '; filtered out', ''), n_pos_tot/max(nrw,1), n_pos_tot, nrw);
fp_log(LG, 'info', 'Share of rows with N_char < N_min*(1-%.0e) (flag in column 36): %.6f  (%d of %d)  [vhi_shrink=%d -> target 0]', ...
       nchar_tol, n_lowN_tot/max(nrw,1), n_lowN_tot, nrw, vhi_shrink);
S.over_unit = struct('n', n_pos_tot, 'share', n_pos_tot/max(nrw,1), 'filtered', filter_over_unit);
S.nchar_below = struct('n', n_lowN_tot, 'share', n_lowN_tot/max(nrw,1), 'tol', nchar_tol, 'vhi_shrink', vhi_shrink);

% (b2) Reasons for rejection
rc = diag_all(:,14); n_proc_d = size(diag_all,1);
n_ok=sum(rc==0); n_zero=sum(rc==1); n_badm=sum(rc==2); n_wint=sum(rc==3); n_yield=sum(rc==4);
n_class2 = sum(diag_all(:,24)==2);
fp_log(LG, 'info', 'Reasons for the rejection of processes (%d in total):', n_proc_d);
fp_log(LG, 'info', '   success=%d | zero PSD=%d | bad moments=%d | Winterstein=%d | all levels yielded=%d', ...
       n_ok, n_zero, n_badm, n_wint, n_yield);
fp_log(LG, 'info', '   Winterstein rejects: %d of %d processes of class 2 (%.2f%%)', n_wint, n_class2, 100*n_wint/max(n_class2,1));
S.rejects = struct('ok',n_ok,'zero_psd',n_zero,'bad_moments',n_badm,'winterstein',n_wint,'yield',n_yield, ...
                   'class2_total',n_class2,'wint_share_class2',n_wint/max(n_class2,1));
m3 = (rc==3);
if any(m3)
    fp_log(LG, 'info', '   Winterstein rejects: medians of the realised Sk=%.3f, Ku=%.3f; median |Sk-target|=%.3f (class 2 zone: |Sk|<=%.2f, Ku<=%.1f)', ...
           median(diag_all(m3,9)), median(diag_all(m3,16)), median(abs(diag_all(m3,9)-diag_all(m3,8))), ...
           cfg.gen.class2_Sk_max, cfg.gen.class2_Ku_max);
    S.rejects.wint_median_Sk = median(diag_all(m3,9));
    S.rejects.wint_median_Ku = median(diag_all(m3,16));
end

valid_proc = diag_all(:,7) > 0;

% (c) Surviving levels by quartile of Su
if any(valid_proc)
    Su_p = diag_all(valid_proc,2); surv_tot = diag_all(valid_proc,4)+diag_all(valid_proc,5);
    qe = quantile(Su_p,[0 .25 .5 .75 1]);
    fp_log(LG, 'info', 'Surviving levels V_scale by quartile of Su (target: about constant, %d in total):', 2*n_scale_levels);
    for qb=1:4, m=Su_p>=qe(qb)&Su_p<=qe(qb+1);
        fp_log(LG, 'info', '   Su[%5.0f..%5.0f]: mean=%.1f (std %.1f)', qe(qb),qe(qb+1),mean(surv_tot(m)),std(surv_tot(m))); end
end
% (c3) Surviving levels BY CLASS
if any(valid_proc)
    cls_v = diag_all(valid_proc,24); surv_c = diag_all(valid_proc,4)+diag_all(valid_proc,5);
    fp_log(LG, 'info', 'Surviving levels V_scale BY CLASS (%d in total):', 2*n_scale_levels);
    for cc=1:numel(class_names), mc=(cls_v==cc);
        if any(mc), fp_log(LG, 'info', '   %-16s: mean=%.1f (std %.1f, N=%d)', class_names{cc}, mean(surv_c(mc)), std(surv_c(mc)), sum(mc)); end
    end
end
% (d) Compressive mean (shares of cycles/damage; the damage is in the PRIMARY mode)
if any(valid_proc)
    fcc = diag_all(valid_proc,17); fcc=fcc(~isnan(fcc));
    fcd = diag_all(valid_proc,18); fcd=fcd(~isnan(fcd));
    if ~isempty(fcc), fp_log(LG, 'info', 'Share of COMPRESSIVE cycles (S_m<0): mean=%.3f median=%.3f (Goodman: %s)', mean(fcc), median(fcc), goodman_mode); end
    if ~isempty(fcd), fp_log(LG, 'info', 'Share of the DAMAGE coming from compressive cycles: mean=%.3f max=%.3f', mean(fcd), max(fcd)); end
    S.compressive = struct('cycles_mean', mean(fcc), 'damage_mean', mean(fcd), 'damage_max', max(fcd));
end

% --- COVERAGE: realised versus target + filling of the achievable region ----
fp_log(LG, 'info', '---------------- COVERAGE ----------------');
ok_c = valid_proc & ~isnan(diag_all(:,21)) & ~isnan(diag_all(:,22));
pid = diag_all(:,1);
in1 = ok_c & (pid>=1) & (pid<=N_samples);
if any(in1)
    p1 = pid(in1);
    dq  = abs(diag_all(in1,21) - q_target(p1));
    dku = abs(diag_all(in1,22) - plan.Ku_marg_target(p1));   % marginal of the stationary branch
    fp_log(LG, 'info', 'Tracking (first pass): median |q_realised - q_target|      = %.3f', median(dq));
    fp_log(LG, 'info', '                       median |Ku_marg_realised - target|  = %.3f', median(dku,'omitnan'));
    S.tracking = struct('median_dq', median(dq), 'median_dKu', median(dku,'omitnan'), ...
                        'q2d_used', P_inv.use_q2d);
end
% Filling of the achievable region {q, Ku(single clip), CV_RMS}
Preal = [diag_all(ok_c,21), min(diag_all(ok_c,22),KuClip), diag_all(ok_c,23)];
Preal = Preal(all(isfinite(Preal),2),:);
try
    [~, Vnew] = convhulln(Preal);
    fp_log(LG, 'info', 'Realised hull volume {q,Ku(clip %g),CV_RMS} = %.4g', KuClip, Vnew);
    S.hull_gen = Vnew;
catch ME
    fp_log(LG, 'warn', 'The hull was not computed (%s)', ME.message); S.hull_gen = NaN;
end
lo=min(Preal,[],1); hi=max(Preal,[],1); Pn=(Preal-lo)./max(hi-lo,eps);
try
    Q=rand(5000,3); d=pdist2(Q,Pn,'euclidean','Smallest',1)';
    fp_log(LG, 'info', 'Internal gap (normalised, coarse): 95%%=%.3f max=%.3f (to be compared with the probe)', quantile(d,0.95), max(d));
    S.gap_p95 = quantile(d,0.95); S.gap_max = max(d);
catch, S.gap_p95 = NaN; S.gap_max = NaN;
end
fp_log(LG, 'info', 'Ranges of the realised predictors (valid processes):');
fp_log(LG, 'info', '   q:[%.3f,%.3f]  Ku_marg:[%.1f,%.1f]  CV_RMS_nonstat:[%.2f,%.2f]', ...
       min(Preal(:,1)),max(Preal(:,1)), min(diag_all(ok_c,22)),max(diag_all(ok_c,22)), ...
       min(Preal(:,3)),max(Preal(:,3)));
% Comparison with the probe at THE SAME clip (a preview of the K3 criterion)
if isfield(MAPS_probe, 'region') && isfield(MAPS_probe.region, 'cloud')
    Cp = MAPS_probe.region.cloud;
    Pp = [Cp(:,1), min(Cp(:,2),KuClip), Cp(:,4)];
    Pp = Pp(all(isfinite(Pp),2),:);
    try
        [~, Vp] = convhulln(Pp);
        fp_log(LG, 'info', 'Hull volume of the probe at the clip %g = %.4g; K3 preview (generator/probe) = %.3f', ...
               KuClip, Vp, S.hull_gen/Vp);
        S.hull_probe = Vp; S.K3_preview = S.hull_gen/Vp;
    catch, end
end

% --- Diagnostics: distribution of the Goodman label shift no_benefit-full_benefit
if ~isempty(acc_gshift)
    GS = double(vertcat(acc_gshift{:}));   % [ClassCode, shift, decades]
    gsh = GS(:,2); gcl = GS(:,1);
    fp_log(LG, 'info', '--- Shift of the Goodman label (no_benefit - full_benefit), decades ---');
    fp_log(LG, 'info', '   all rows: median=%.4f  q25=%.4f  q75=%.4f  q99=%.4f  max=%.4f', ...
           median(gsh), quantile(gsh,0.25), quantile(gsh,0.75), quantile(gsh,0.99), max(gsh));
    gs_rows = cell(4,1);
    for cc = 1:4
        mcc = (gcl==cc);
        gs_rows{cc} = [cc, sum(mcc), median(gsh(mcc)), quantile(gsh(mcc),0.25), quantile(gsh(mcc),0.75), max(gsh(mcc))];
        fp_log(LG, 'info', '   %-16s: median=%.4f  [q25=%.4f q75=%.4f]  max=%.4f (N=%d)', ...
               class_names{cc}, gs_rows{cc}(3), gs_rows{cc}(4), gs_rows{cc}(5), gs_rows{cc}(6), gs_rows{cc}(2));
    end
    Tgs = array2table(vertcat(gs_rows{:}), 'VariableNames', ...
        {'ClassCode','N_rows','median_shift','q25','q75','max_shift'});
    writetable(Tgs, local_res_csv(cfg, 'gen_goodman_shift'));
    S.goodman_shift = struct('median', median(gsh), 'q25', quantile(gsh,0.25), ...
                             'q75', quantile(gsh,0.75), 'q99', quantile(gsh,0.99), 'max', max(gsh));
    try
        sub = 1:max(1,floor(numel(gsh)/2e5)):numel(gsh);
        figG = figure('Position',[60 60 760 420], 'Visible','off');
        boxplot(gsh(sub), gcl(sub), 'Labels', class_names, 'Symbol', '');
        ylabel('\Delta log_{10}(D/T): no\_benefit - full\_benefit, decades'); grid on;
        title('Shift of the label caused by the Goodman convention, by class');
        fp_savefig(cfg, figG, 'gen_goodman_shift', ...
            'Shift of the primary label between the Goodman modes, by ZMNL class', ...
            'gen_stat_nonstat.m', ...
            sprintf('median=%.4f; q75=%.4f; max=%.4f', S.goodman_shift.median, S.goodman_shift.q75, S.goodman_shift.max), ...
            'Difference of log10(D/T) between the conservative (no benefit) and the full account of the compressive mean in the Goodman correction');
        close(figG);
    catch ME, fp_log(LG,'warn','The Goodman shift figure was skipped (%s).', ME.message);
    end
end

% --- Diagnostics: label noise over the k-averaged processes ------------------
if ~isempty(acc_noise)
    NZ = vertcat(acc_noise{:});   % [pid cls kavg noise]
    fp_log(LG, 'info', '--- Label noise (std of log10(D/T) over %d realisations; %d processes) ---', navg_k, size(NZ,1));
    fp_log(LG, 'info', '   median std of a single label = %.4f decades; q90 = %.4f; averaging over k=%d reduces it by about a factor of %.2f', ...
           median(NZ(:,4)), quantile(NZ(:,4),0.90), navg_k, sqrt(navg_k));
    nz_rows = cell(4,1);
    for cc = 1:4
        mcc = NZ(:,2)==cc;
        if any(mcc), nz_rows{cc} = [cc, sum(mcc), median(NZ(mcc,4)), quantile(NZ(mcc,4),0.90)];
        else, nz_rows{cc} = [cc, 0, NaN, NaN]; end
    end
    Tnz = array2table(vertcat(nz_rows{:}), 'VariableNames', {'ClassCode','N_proc','median_sigma','q90_sigma'});
    writetable(Tnz, local_res_csv(cfg, 'gen_label_noise'));
    S.label_noise = struct('n_proc', size(NZ,1), 'k', navg_k, ...
                           'median_sigma', median(NZ(:,4)), 'q90_sigma', quantile(NZ(:,4),0.90));
    try
        figN = figure('Position',[60 60 700 400], 'Visible','off');
        histogram(NZ(:,4), 40); grid on;
        xlabel('std of log_{10}(D/T) over the realisations, decades'); ylabel('processes');
        title(sprintf('Noise of a single label (k=%d, %d processes)', navg_k, size(NZ,1)));
        fp_savefig(cfg, figN, 'gen_label_noise', ...
            'Distribution of the label std over independent realisations (estimate of the label noise)', ...
            'gen_stat_nonstat.m', ...
            sprintf('median_sigma=%.4f; q90=%.4f; k=%d', S.label_noise.median_sigma, S.label_noise.q90_sigma, navg_k), ...
            'The intrinsic noise of the synthetic label log10(D/T) as the lower bound of the achievable RMSE of the surrogate');
        close(figN);
    catch ME, fp_log(LG,'warn','The label noise figure was skipped (%s).', ME.message);
    end
end

% --- Diagnostics: rows with log10(D/T)>0 -------------------------------------
if ~isempty(acc_over)
    OV = double(vertcat(acc_over{:}));
    Tov = array2table(OV, 'VariableNames', {'ProcessID','ClassCode','SpecCode','Scale_RMS','Ku','CF_eq','Target_log_D_T'});
    writetable(Tov, local_res_csv(cfg, 'gen_over_unit_rows'));
    fp_log(LG, 'info', 'Rows with log10(D/T)>0 written: %d (%.4f%%) -> results/gen_over_unit_rows_%s.csv', ...
           size(OV,1), 100*size(OV,1)/max(total_rows,1), cfg.vtag);
elseif n_pos_tot > 0 && filter_over_unit
    fp_log(LG, 'info', 'The rows with log10(D/T)>0 were removed by the filter filter_over_unit: %d of them.', n_pos_tot);
end

% --- Diagnostics: actual filling by material AFTER the generation ------------
fp_log(LG, 'info', '--- Material diagnostics: actual filling after the pre-filter ---');
ns1 = diag_all(valid_proc,4); ns2 = diag_all(valid_proc,5);
dead_share = mean(diag_all(:,7) == 0);
med_ns1 = median(ns1); med_ns2 = median(ns2);
if isempty(acc_nchar), nch_med=NaN; nch_q05=NaN; nch_q95=NaN;
else, nch_med=median(acc_nchar); nch_q05=quantile(acc_nchar,0.05); nch_q95=quantile(acc_nchar,0.95); end
fp_log(LG, 'info', '   surviving levels: branch 1 median=%.1f, branch 2 median=%.1f (out of %d); dead processes (valid_count=0): %.2f%%', ...
       med_ns1, med_ns2, n_scale_levels, 100*dead_share);
fp_log(LG, 'info', '   N_char of the surviving rows (sample %d): median=%.3g, [q05=%.3g, q95=%.3g] against the plan [%.0e, %.0e]', ...
       numel(acc_nchar), nch_med, nch_q05, nch_q95, N_min, N_max);
Tmd = table();
Tmd.metric = {'median_n_surv_branch1'; 'median_n_surv_branch2'; 'dead_proc_share'; ...
              'over_unit_row_share'; 'nchar_below_row_share'; 'prefilter_rej_share_initial'; ...
              'prefilter_n_iter'; 'prefilter_n_forced'; 'nchar_sample_median'; 'nchar_sample_q05'; 'nchar_sample_q95'};
Tmd.value  = [med_ns1; med_ns2; dead_share; n_pos_tot/max(nrw,1); n_lowN_tot/max(nrw,1); ...
              MATST.rej_share_initial; MATST.n_iter; MATST.n_forced; nch_med; nch_q05; nch_q95];
writetable(Tmd, local_res_csv(cfg, 'gen_mat_diagnostics'));
S.mat_diag = struct('median_n_surv', [med_ns1 med_ns2], 'dead_share', dead_share, ...
                    'nchar_sample', [nch_med nch_q05 nch_q95], 'prefilter', MATST);
% Realised scale and warp (from the process diagnostics, columns 27/28):
fsc_ok = diag_all(isfinite(diag_all(:,27)), 27);
fm_ok  = diag_all(diag_all(:,14) == 0, 28);
S.freq_fm = struct('fscale_range_cfg', cfg.gen.fscale_range, ...
                   'fscale_med', median(fsc_ok), ...
                   'fscale_q05_q95', [quantile(fsc_ok,0.05), quantile(fsc_ok,0.95)], ...
                   'fm_share_cfg', FMC.share, 'fm_only_share_cfg', FMC.only_share, ...
                   'fm_applied_share', mean(fm_ok));
fp_log(LG, 'info', 'fscale median=%.3g [q05=%.3g, q95=%.3g]; the warp was applied to %.1f%% of the valid processes (plan %.0f%%).', ...
       S.freq_fm.fscale_med, S.freq_fm.fscale_q05_q95(1), S.freq_fm.fscale_q05_q95(2), ...
       100*S.freq_fm.fm_applied_share, 100*FMC.share);
% Soft reference values (the parameters are NOT tuned automatically - only a warning is issued):
if min(med_ns1, med_ns2) < 20
    fp_log(LG, 'warn', ['The median number of surviving levels (%.1f/%.1f) is BELOW the reference value of 20 per branch. Options to discuss: ' ...
        'raise r_min of the pre-filter (currently %.2f); narrow b_range from below; narrow a_range from above. ' ...
        'No automatic tuning was performed.'], med_ns1, med_ns2, cfg.gen.mat.prefilter.r_min);
end
if dead_share > dead_share_warn
    fp_log(LG, 'warn', ['The share of completely dead processes %.2f%% is ABOVE the reference value %.0f%%. Options: tighten ' ...
        'the pre-filter (r_min above the empirical minimum of r over the dataset); see the map gen_mat_feasibility_%s. ' ...
        'No automatic tuning was performed.'], 100*dead_share, 100*dead_share_warn, cfg.vtag);
else
    fp_log(LG, 'info', 'The share of dead processes %.2f%% is at or below the reference value %.0f%% (pre-filter r_min = %.2f).', ...
           100*dead_share, 100*dead_share_warn, cfg.gen.mat.prefilter.r_min);
end
try
    figM = figure('Position',[60 60 1180 640], 'Visible','off');
    subplot(2,3,1); histogram(ns1, -0.5:1:(n_scale_levels+0.5)); grid on;
    xlabel('surviving levels, branch 1'); ylabel('processes'); title(sprintf('median %.1f', med_ns1));
    subplot(2,3,2); histogram(ns2, -0.5:1:(n_scale_levels+0.5)); grid on;
    xlabel('surviving levels, branch 2'); title(sprintf('median %.1f', med_ns2));
    subplot(2,3,3);
    if ~isempty(acc_nchar), histogram(log10(acc_nchar), 50); hold on; end
    xline(log10(N_min),'r--'); xline(log10(N_max),'r--'); grid on;
    xlabel('lg N_{char} of the surviving levels'); title(sprintf('N_{char} (sample of %d rows)', numel(acc_nchar)));
    subplot(2,3,4); histogram(mat_planned(:,1), 40); grid on;
    xlabel('Su, MPa'); ylabel('processes'); title('Marginal of Su (plan, all passes)');
    subplot(2,3,5); histogram(log10(mat_planned(:,2)), 40); grid on;
    xlabel('lg(a), MPa'); title('Marginal of a (plan; log sampling)');
    subplot(2,3,6); histogram(mat_planned(:,3), 40); grid on;
    xlabel('b'); title('Marginal of b (plan)');
    fp_savefig(cfg, figM, 'gen_mat_diagnostics', ...
        'Actual filling by material AFTER the generation', ...
        'gen_stat_nonstat.m', ...
        sprintf('med_n_surv=[%.1f %.1f]; dead=%.3f%%; rej0=%.2f%%; n_forced=%d', ...
                med_ns1, med_ns2, 100*dead_share, 100*MATST.rej_share_initial, MATST.n_forced), ...
        'Surviving levels per branch, N_char of the surviving rows and marginals of the planned material (Su, a, b)');
    close(figM);
catch ME, fp_log(LG,'warn','The material diagnostics figure was skipped (%s).', ME.message);
end

%% 6. VISUALISATION (coverage cloud, target, example processes, Winterstein rejects)
try
    figC = figure('Position',[60 60 900 380], 'Visible','off');
    subplot(1,2,1); scatter(Preal(:,1), Preal(:,2), 6,'filled','MarkerFaceAlpha',0.2);
    xlabel('q'); ylabel(sprintf('Ku_{marg} (clip %g)', KuClip)); title(sprintf('Coverage (q, Ku) - %s', cfg.version.generator)); grid on;
    subplot(1,2,2); scatter(diag_all(ok_c,23), min(diag_all(ok_c,22),KuClip), 6,'filled','MarkerFaceAlpha',0.2);
    xlabel('CV_{RMS} non-stationary'); ylabel(sprintf('Ku_{marg} (clip %g)', KuClip)); title('Coverage (CV\_RMS, Ku)'); grid on;
    fp_savefig(cfg, figC, 'gen_coverage', ...
        'Realised coverage of the predictor space (valid processes)', ...
        'gen_stat_nonstat.m', ...
        sprintf('hull=%.4g; gap_p95=%.3f; N_proc=%d', S.hull_gen, S.gap_p95, sum(ok_c)), ...
        'Filling of the achievable region {q, Ku, CV_RMS} by the inverse Sobol sample');
    close(figC);
catch ME, fp_log(LG, 'warn', 'The coverage figure was skipped (%s).', ME.message);
end
try
    figT = figure('Position',[60 60 900 380], 'Visible','off');
    subplot(1,2,1); histogram(acc_t17, 60); hold on;
    xline(log10(target_floor), 'r--', 'LineWidth', 1.5);
    xlabel('log_{10}(D/T)'); ylabel('rows (sample)'); grid on;
    title(sprintf('Primary target (%s), sample of %d rows', goodman_mode, numel(acc_t17)));
    subplot(1,2,2); qqplot(acc_t17); title('Q-Q plot of the target'); grid on;
    fp_savefig(cfg, figT, 'gen_target_hist', ...
        'Distribution of the primary target log10(D/T) (sample of every 10th row)', ...
        'gen_stat_nonstat.m', ...
        sprintf('median=%.2f; over_unit_share=%.2e', median(acc_t17), n_pos_tot/max(nrw,1)), ...
        'Histogram and Q-Q plot of the primary label of damage per second');
    close(figT);
catch ME, fp_log(LG, 'warn', 'The target figure was skipped (%s).', ME.message);
end
try
    ex = {};
    for f = 1:3
        k = find(cellfun(@(p) isstruct(p) && p.spec_type==f, plot_data_global), 1);
        if ~isempty(k), ex{end+1} = plot_data_global{k}; end %#ok<AGROW>
    end
    if ~isempty(ex)
        ne = numel(ex);
        figE = figure('Position',[60 60 420*ne 560], 'Visible','off');
        for e = 1:ne
            ps = ex{e}; nsh = min(numel(ps.t), 6*fs);
            subplot(2,ne,e); plot(ps.t(1:nsh), ps.Z(1:nsh)); hold on;
            plot(ps.t(1:nsh), ps.A(1:nsh)*max(abs(ps.Z(1:nsh))), 'r', 'LineWidth', 1.2);
            xlabel('t, s'); title(sprintf('PSD family %d, envelope code %d', ps.spec_type, ps.env_type)); grid on;
            subplot(2,ne,ne+e); plot(freq_vec, ps.Gx); xlim([0 cfg.signal.f_max_plot]);
            xlabel('f, Hz'); ylabel('G(f)'); grid on;
        end
        fp_savefig(cfg, figE, 'gen_examples', ...
            'Examples of realisations by PSD family (signal + envelope; PSD of the plan)', ...
            'gen_stat_nonstat.m', sprintf('families=%d', ne), ...
            'Illustrative realisations of the non-stationary branch by PSD family');
        close(figE);
    end
catch ME, fp_log(LG, 'warn', 'The examples figure was skipped (%s).', ME.message);
end
try
    if any(m3)
        figW = figure('Position',[60 60 620 460], 'Visible','off');
        scatter(diag_all(m3,9), diag_all(m3,16), 14, 'filled', 'MarkerFaceAlpha', 0.5); hold on;
        xline( cfg.gen.class2_Sk_max, 'r--'); xline(-cfg.gen.class2_Sk_max, 'r--');
        yline(min(cfg.gen.class2_Ku_max, 7.0), 'r--'); yline(3.05, 'r:');
        xlabel('realised Sk'); ylabel('realised Ku'); grid on;
        title(sprintf('Winterstein rejects (%d processes): realised moments against the class 2 zone', sum(m3)));
        fp_savefig(cfg, figW, 'gen_wint_rejects', ...
            'Realised Sk/Ku of the processes rejected by the Winterstein accuracy control', ...
            'gen_stat_nonstat.m', ...
            sprintf('n_wint=%d; share_class2=%.3f%%', n_wint, 100*n_wint/max(n_class2,1)), ...
            'Position of the rejected realisations with respect to the working zone of the Winterstein class');
        close(figW);
    end
catch ME, fp_log(LG, 'warn', 'The Winterstein rejects figure was skipped (%s).', ME.message);
end

%% 7. Machine-readable summary and return value
S.elapsed_s = toc(t_stage);
fp_save_results(cfg, 'gen_stats', S);
R = struct('dataset', data_name, 'meta', meta_name, 'total_rows', total_rows, 'stats', S);
fp_log(LG, 'info', 'Generator finished in %.1f s. Dataset: %s', S.elapsed_s, data_name);
fp_log_close(LG);
end

%% =========================================================================
% LOCAL FUNCTIONS
% =========================================================================

% --- ONE REALISATION OF A PROCESS: PSD -> synthesis -> ZMNL -> envelope ->
%     features/rainflow over the 2 branches. The random stream is set by the
%     CALLING code (the Threefry substream of the process/realisation); the
%     order of the calls to rand is fixed.
%     err='' on success; rc: 1 zero PSD, 2 bad moments, 3 Winterstein reject.
function [err, rc, out] = local_realize(i, fam, pparam, cls, dsa, epsv, Skcl, Kum, SkT_full, ...
        envf, envd, envc, want_plot, freq_vec, fs, N_time, T_total, dc_full, ...
        psd_method, welch_nseg, welch_overlap, b_j, wtolSk, wtolKu, fscale_i, fm_i)
    err = ''; rc = 0;
    out = struct('parseval',NaN,'Sk_target_used',NaN,'base_Sk',NaN,'base_Ku',NaN, ...
                 'chi4_realized',NaN,'plotdata',[],'br',[], ...
                 'fm_applied',0,'fm_rate_cv',0,'fscale',fscale_i);
    f_curr = freq_vec;

    % --- 1. Generation of the PSD from the PLAN (family + shape parameter + fscale)
    Gx = fp_psd_from_plan(fam, pparam, f_curr, fs, fscale_i);
    if sum(Gx) == 0
        err = sprintf('Process %d: Zero PSD generated.', i); rc = 1; return;
    end
    % --- 2. Spectral moments of the base PSD (validity check) ----------------
    df = f_curr(2) - f_curr(1);
    m0_base = sum(Gx * df); m2_base = sum((f_curr.^2).*Gx*df); m4_base = sum((f_curr.^4).*Gx*df);
    if m0_base <= 0 || m2_base <= 0 || m4_base <= 0
        err = sprintf('Process %d: Invalid spectral moments.', i); rc = 2; return;
    end
    % --- 3. Synthesis of the signal (IFFT, Hermitian mirror) ------------------
    [x_base, parseval_ratio] = fp_synth_from_psd(Gx, f_curr, fs, N_time, dc_full);
    out.parseval = parseval_ratio;
    assert(abs(parseval_ratio - 1) < 0.05, ...
        sprintf('Process %d: Parseval check failed (var/m0=%.4f).', i, parseval_ratio));
    % --- 4. ZMNL according to the PLAN (the class follows the achievability of the target)
    [x_norm, Sk_target_used] = fp_zmnl_apply(x_base, cls, dsa, epsv, Skcl, Kum, SkT_full);
    out.Sk_target_used = Sk_target_used;
    out.base_Sk = skewness(x_norm); out.base_Ku = kurtosis(x_norm);
    % Accuracy control of the Winterstein transform: outside the tolerance the process is rejected
    if cls == 2
        Ku_t_clip = min(max(Kum, 3.05), 7.0);
        if abs(out.base_Sk - Skcl) > wtolSk || abs(out.base_Ku - Ku_t_clip) > wtolKu
            err = sprintf('Process %d: Winterstein mismatch (Sk=%.2f Ku=%.2f).', i, out.base_Sk, out.base_Ku);
            rc = 3; return;
        end
    end
    % --- 5. Envelope of branch 2 from the PLAN (family + depth) ---------------
    t_vec = (0:numel(x_norm)-1)'/fs;
    A_t = fp_envelope_family(envf, envd, t_vec, T_total, fs);
    % "FM only" mode: the amplitude modulation is damped by the gain am_gain<1
    % (realistic: the speed modulates the amplitude only weakly), which covers
    % the field corner "low CV_RMS + high CV_v0" (the all-terrain vehicle, with
    % windows of quasi-stationary amplitude and a "breathing" frequency).
    if fm_i.am_gain < 1
        A_t = 1 + fm_i.am_gain * (A_t - 1);
        A_t = max(A_t, 0);
    end
    A2m = mean(A_t.^2); out.chi4_realized = mean(A_t.^4)/max(A2m,eps)^2;
    Z_t = x_norm .* A_t; Z_t = Z_t - mean(Z_t);

    % --- 5b. Frequency-modulating warp of the time axis of branch 2 -----------
    % Physics: a variable machine speed scales the instantaneous frequency of the
    % excitation. The warp does NOT change the marginal (Sk/Ku/RMS are
    % preserved) but modulates the zero-crossing rate block by block, so CV_v0
    % becomes a design variable and the realised q grows slightly (the
    % modulation widens the spectrum) - everything is measured on the realised
    % signal by the same feature functions below.
    % Anti-aliasing guard: the upper content of the carrier (with a factor of 2
    % margin for the ZMNL harmonics) multiplied by max(rate) must stay at or
    % below 0.45*fs; otherwise the warp is dropped.
    if fm_i.on
        i_hi = find(Gx > 1e-6*max(Gx), 1, 'last');
        f_hi_sig = f_curr(max(i_hi, 2));
        r_cap = (0.45*fs) / max(2*f_hi_sig, eps);
        r_hi_eff = min(fm_i.rate_hi, r_cap);
        if r_hi_eff >= 1.15
            R_env = fp_envelope_family(fm_i.envf, fm_i.envd, t_vec, T_total, fs);
            rate = 1 + fm_i.g * (R_env/max(mean(R_env),eps) - 1);
            rate = min(max(rate, fm_i.rate_lo), r_hi_eff);
            [Z_t, WFM] = fp_time_warp(Z_t, rate, fm_i.oversample);
            Z_t = Z_t - mean(Z_t);
            out.fm_applied = 1; out.fm_rate_cv = WFM.rate_cv;
        end
    end
    if want_plot
        out.plotdata = struct('t', t_vec, 'Z', Z_t, 'A', A_t, 'Gx', Gx, ...
                              'spec_type', fam, 'env_type', envc);
    end
    % --- 6. Features and rainflow over the 2 branches -------------------------
    signals_to_process = {x_norm, Z_t};
    [~, max_idx] = max(Gx); f_dom = max(f_curr(max_idx), 0.1);
    N_win = min(max(round(100*fs/f_dom), fs), floor(N_time/4));
    br = struct('actual_Sk',{},'actual_Ku',{},'gamma_spec',{},'q_vanmarcke',{},'nu0_spec',{}, ...
                'CV_RMS',{},'I_max',{},'CV_v0',{},'E_TC',{},'nu0_count',{}, ...
                'Count',{},'Range',{},'Mean',{},'max_abs',{},'std_sig',{},'s_unit',{},'CF_eq',{});
    for sig_idx = 1:2
        current_signal = signals_to_process{sig_idx};
        bb = struct();
        bb.actual_Sk = skewness(current_signal); bb.actual_Ku = kurtosis(current_signal);
        if strcmp(psd_method, 'welch')
            [Pxx, f_psd] = fp_welch_psd(current_signal, fs, welch_nseg, welch_overlap);
        else
            L_sig = length(current_signal); win = hann(L_sig);
            cs_w = current_signal .* win; win_pow = sum(win.^2)/L_sig;
            Xf = fft(cs_w); Pxx = (abs(Xf).^2)/(fs*L_sig*win_pow);
            N_half = floor(L_sig/2)+1; Pxx = Pxx(1:N_half); Pxx(2:end-1)=2*Pxx(2:end-1);
            f_psd = (0:N_half-1)'*(fs/L_sig);
        end
        [bb.gamma_spec, bb.q_vanmarcke, bb.nu0_spec] = fp_moments_from_psd(Pxx, f_psd);
        % [MINOR] Note on the feature CV_v0 (variation of the zero-crossing rate
        % across blocks): a multiplicative envelope A(t)>0 does not by itself
        % move the zeros of the carrier x_norm (the zero crossings of
        % Z_t = x_norm*A_t coincide with those of the carrier up to the small
        % shift caused by the re-centring Z_t - mean(Z_t)), so for rows WITHOUT
        % the warp the spread of CV_v0 is the counting statistics of the blocks.
        % CV_v0 becomes a design variable through the frequency-modulating warp
        % of the time axis (fp_time_warp, block 5b above), which modulates the
        % zero-crossing rate block by block (see the header of
        % lib/fp_block_stats.m).
        bs = fp_block_stats(current_signal, N_win, fs, T_total);
        bb.CV_RMS = bs.CV_RMS; bb.I_max = bs.I_max; bb.CV_v0 = bs.CV_v0;
        bb.E_TC = bs.E_TC; bb.nu0_count = bs.nu0_count;
        rf_data_base = rainflow(current_signal);
        bb.Count = rf_data_base(:,1); bb.Range = rf_data_base(:,2); bb.Mean = rf_data_base(:,3);
        bb.max_abs = max(abs(current_signal)); bb.std_sig = std(current_signal);
        m_SN = -1/b_j;
        num_su = sum(bb.Count .* (bb.Range/2).^m_SN); den_su = sum(bb.Count);
        s_unit = (num_su/max(den_su,eps))^(1/m_SN);
        if ~isfinite(s_unit) || s_unit <= 0, s_unit = max(bb.Range)/2; end
        bb.s_unit = s_unit;
        bb.CF_eq = s_unit / max(bb.std_sig, eps);
        br(sig_idx) = bb;
    end
    out.br = br;
end

% --- Densification plan: resampling of the underfilled ACHIEVABLE cells
%     according to the realised cloud of the previous passes (a static
%     optimisation of the input). The blending/coloured-noise decisions come
%     from the dedicated stream of this pass.
function [Su,a,b,plan,envf,qT,SkT,CVt,ST] = local_build_densify_plan(diag_all, Ndens, CAL, P_inv, ...
                                                                  qlo,qhi,Skhi,Kulo,Kuhi,CVhi, seed, ...
                                                                  mat, N_max, redraw_seed, pass)
    rs = RandStream('Threefry','Seed',seed); RandStream.setGlobalStream(rs);
    ST = struct('rej_share_initial',0,'n_iter',0,'n_forced',0,'n_final_bad',0);
    ok = (diag_all(:,14)==0) & isfinite(diag_all(:,21)) & isfinite(diag_all(:,22)) & isfinite(diag_all(:,23));
    Q = [diag_all(ok,21), min(diag_all(ok,22),Kuhi), diag_all(ok,23)];   % {q, Ku_marg(clipped), CV}
    nb = [8 8 6]; edges = cell(3,1);
    for d=1:3, edges{d} = linspace(min(Q(:,d)), max(Q(:,d))+eps, nb(d)+1); end
    ix=discretize(Q(:,1),edges{1}); iy=discretize(Q(:,2),edges{2}); iz=discretize(Q(:,3),edges{3});
    gd = ~isnan(ix)&~isnan(iy)&~isnan(iz); ix=ix(gd); iy=iy(gd); iz=iz(gd);
    cnt = accumarray([ix iy iz], 1, nb);
    occ = cnt>0; med = median(cnt(occ)); target = round(0.75*med);
    deficit = max(target - cnt, 0).*occ;    % the deficit is counted ONLY in the occupied (that is, achievable) cells
    idx = find(deficit>0);
    if isempty(idx)
        Su=[];a=[];b=[];plan=struct('psd_family',[],'psd_param',[],'zmnl_class',[],'delta_sas',[], ...
            'eps_sas',[],'Sk_class',[],'Ku_marg_target',[],'env_depth',[],'chi4_target',[],'env_family',[]);
        envf=[];qT=[];SkT=[];CVt=[]; return;
    end
    [ci,cj,ck] = ind2sub(nb, idx); defv = deficit(idx);
    reps = max(round(Ndens * defv/sum(defv)), 1);
    qc=[]; kc=[]; cc=[];
    for k=1:numel(defv)
        cq = 0.5*(edges{1}(ci(k))+edges{1}(ci(k)+1));
        cK = 0.5*(edges{2}(cj(k))+edges{2}(cj(k)+1));
        cz = 0.5*(edges{3}(ck(k))+edges{3}(ck(k)+1));
        qc=[qc; repmat(cq,reps(k),1)]; kc=[kc; repmat(cK,reps(k),1)]; cc=[cc; repmat(cz,reps(k),1)]; %#ok<AGROW>
    end
    M = numel(qc);
    jit = @(v,lo,hi,sc) min(max(v + sc*(rand(numel(v),1)-0.5), lo), hi);
    qT  = jit(qc, qlo, qhi, (qhi-qlo)/8);
    KugT= jit(kc, Kulo, Kuhi, (Kuhi-Kulo)/8);
    CVt = jit(cc, 0, CVhi, CVhi/6);
    SkT = -Skhi + 2*Skhi*rand(M,1);
    u5 = rand(M,1);
    u6 = rand(M,1); u7 = rand(M,1); u_beta = rand(M,1);   % blending decisions of this pass
    plan = fp_invert_targets(qT, SkT, KugT, CVt, u5, u6, u7, u_beta, CAL, P_inv);
    envf = plan.env_family;   % the family chosen depending on CV
    % The material comes from the SINGLE source cfg.gen.mat (log-uniform a,
    % pre-filter); the LHS uses the global stream of this pass and the redraw
    % uses Threefry(redraw_seed+pass).
    [Su, a, b, ST] = local_sample_material(M, mat, N_max, redraw_seed, pass);
end

% --- Sampling of the material (Su,a,b) from cfg.gen.mat [CRITICAL] ------------
%     The LHS stratification is performed on the CURRENT global stream (the
%     first pass uses twister(master_seed), the densification uses
%     Threefry(master_seed+pass)); the redraw of the triples rejected by the
%     pre-filter uses the DEDICATED local stream
%     Threefry(redraw_seed+redraw_offset): offset=0 for the first pass and
%     offset=pass for the densification (complete determinism, the streams do
%     not intersect).
%     Pre-filter: a triple is rejected if r_min*a*N_max^b > 0.9*Su - the
%     survival condition of the lowest level V_lo is r*a*N_max^b <= 0.9*Su with
%     r = max|x|/s_unit (a narrow-band Gaussian process at m=9 gives r ~= 2,
%     burst envelopes reach about 6-8), so the pre-filter removes only the
%     guaranteed dead triples.
%     After max_iter iterations the remainder is projected in a onto the
%     compatibility boundary (deterministically; the counter n_forced goes to
%     the log and to gen_mat_diagnostics).
function [Su, a, b, ST] = local_sample_material(N, mat, N_max, redraw_seed, redraw_offset)
    L = lhsdesign(N, 3);
    [Su, a, b] = local_mat_transform(L, mat);
    ST = struct('rej_share_initial', 0, 'n_iter', 0, 'n_forced', 0, 'n_final_bad', 0);
    if ~(isfield(mat, 'prefilter') && mat.prefilter.enable), return; end
    r_min = mat.prefilter.r_min; max_iter = mat.prefilter.max_iter;
    bad = (r_min .* a .* N_max.^b) > 0.9*Su;
    ST.rej_share_initial = mean(bad);
    rs_mat = RandStream('Threefry', 'Seed', redraw_seed + redraw_offset);
    it = 0;
    while any(bad) && it < max_iter
        nb = sum(bad);
        U = rand(rs_mat, nb, 3);
        [Su(bad), a(bad), b(bad)] = local_mat_transform(U, mat);
        bad = (r_min .* a .* N_max.^b) > 0.9*Su;
        it = it + 1;
    end
    ST.n_iter = it;
    if any(bad)
        ST.n_forced = sum(bad);
        a(bad) = 0.9*Su(bad) ./ (r_min .* N_max.^b(bad));   % projection onto the compatibility boundary
        a(bad) = min(max(a(bad), mat.a_range(1)), mat.a_range(2));
        ST.n_final_bad = sum((r_min .* a .* N_max.^b) > 0.9*Su);  % >0 only when a is clipped from below
    end
end

% --- Transformation [0,1]^3 -> physical (Su,a,b) according to cfg.gen.mat -----
function [Su, a, b] = local_mat_transform(U, mat)
    Su = mat.Su_range(1) + U(:,1) .* (mat.Su_range(2) - mat.Su_range(1));
    if mat.a_log_sampling
        la = log10(mat.a_range(1)) + U(:,2) .* (log10(mat.a_range(2)) - log10(mat.a_range(1)));
        a  = 10.^la;
    else
        a  = mat.a_range(1) + U(:,2) .* (mat.a_range(2) - mat.a_range(1));
    end
    b = mat.b_range(1) + U(:,3) .* (mat.b_range(2) - mat.b_range(1));
end

% --- Material compatibility map BEFORE the generation (diagnostics) ----------
%     A grid b x lg(a) at three reference values of Su; the rejection is
%     determined by the triple: r_min*a*N_max^b > 0.9*Su. The line is the
%     compatibility boundary lg(a) = lg(0.9*Su/r_min) - b*lg(N_max) (linear in b).
function local_plot_mat_feasibility(cfg, N_max, LG)
    mat = cfg.gen.mat;
    if ~(isfield(mat, 'prefilter') && mat.prefilter.enable), return; end
    r_min = mat.prefilter.r_min;
    la = linspace(log10(mat.a_range(1)), log10(mat.a_range(2)), 121);
    bg = linspace(mat.b_range(1), mat.b_range(2), 121);
    [LA, BB] = meshgrid(la, bg);
    Su_ref = [200 700 2000];
    try
        figF = figure('Position',[60 60 1180 380], 'Visible','off');
        shares = zeros(1,3);
        for k = 1:3
            REJ = (r_min .* 10.^LA .* N_max.^BB) > 0.9*Su_ref(k);
            shares(k) = mean(REJ(:));
            subplot(1,3,k);
            imagesc(la, bg, double(REJ)); axis xy;
            colormap(gca, [0.85 0.92 0.85; 0.90 0.55 0.55]);
            hold on;
            b_line = linspace(mat.b_range(1), mat.b_range(2), 50);
            a_line = log10(0.9*Su_ref(k)/r_min) - b_line*log10(N_max);
            plot(a_line, b_line, 'k-', 'LineWidth', 1.4);
            xlabel('lg(a), MPa'); ylabel('b'); grid on;
            title(sprintf('Su = %g MPa: %.1f%% of the grid rejected', Su_ref(k), 100*shares(k)));
        end
        fp_savefig(cfg, figF, 'gen_mat_feasibility', ...
            'Map of the material compatibility pre-filter (a, b, Su) BEFORE the generation', ...
            'gen_stat_nonstat.m', ...
            sprintf('r_min=%.2f; N_max=%.0e; share_rej_grid=[%.3f %.3f %.3f]', r_min, N_max, shares(1), shares(2), shares(3)), ...
            'Red zone: r_min*a*N_max^b > 0.9*Su - no level survives for sure; the line is the compatibility boundary');
        close(figF);
    catch ME
        fp_log(LG, 'warn', 'The material compatibility map was skipped (%s).', ME.message);
    end
end

% --- Assembly of the Dataset table (the category valuesets are taken from the
%     lengths of the name arrays, which is robust to an extension of the
%     spec/env families) -------------------------------------------------------
function T = local_build_dataset_table(M, class_names, spec_names, env_names)
    T = table();
    T.ProcessID = M(:,1); T.Su=M(:,2); T.a=M(:,3); T.b=M(:,4);
    T.ClassName    = categorical(M(:,5), 1:numel(class_names), class_names);
    T.SpecTypeName = categorical(M(:,6), 1:numel(spec_names), spec_names);
    T.Scale_RMS=M(:,7); T.gamma_spec=M(:,8); T.q=M(:,9); T.nu0=M(:,10);
    T.Sk=M(:,11); T.Ku=M(:,12); T.CV_RMS=M(:,13); T.I_max=M(:,14); T.CV_v0=M(:,15); T.E_TC=M(:,16);
    T.Target_log_D_T=M(:,17); T.Is_Stationary=logical(M(:,18));
    T.EnvTypeName  = categorical(M(:,19), 0:(numel(env_names)-1), env_names);
    T.Env_P1=M(:,20); T.Env_P2=M(:,21); T.RMS_realized=M(:,22); T.is_floored=logical(M(:,23));
    T.nu0_count=M(:,24); T.CF_eq=M(:,25);
    T.q_target=M(:,26); T.Ku_marg_target=M(:,27); T.Sk_target=M(:,28); T.CV_RMS_target=M(:,29);
    T.psd_family_code=M(:,30); T.env_family_code=M(:,31); T.chi4_realized=M(:,32);
    T.Target_log_D_T_alt=M(:,33); T.Compr_Damage_Share=M(:,34);
    T.is_over_unit=logical(M(:,35)); T.is_Nchar_below=logical(M(:,36));
    T.n_avg=M(:,37); T.T_record_s=M(:,38);
    if size(M,2) >= 41                                   % full schema (41 columns)
        T.fscale=M(:,39); T.is_FM=logical(M(:,40)); T.FM_rate_CV=M(:,41);
    end
end

% --- Path of the result table of the stage ------------------------------------
function p = local_res_csv(cfg, nm)
    if ~exist(cfg.paths.results, 'dir'), mkdir(cfg.paths.results); end
    p = fullfile(cfg.paths.results, sprintf('%s_%s.csv', nm, cfg.vtag));
end

% --- Ternary helper for the log lines ----------------------------------------
function s = local_tern(cond, s1, s2)
    if cond, s = s1; else, s = s2; end
end
