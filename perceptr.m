function R = perceptr(cfg)
%% =========================================================================
% perceptr.m - PERCEPTRON: REGRESSION OF FATIGUE DAMAGE (4 targets)
% (stage 4 of the pipeline; called by run_pipeline.m or standalone without an
% argument)
%
% ISOLATION AND DOMAIN CONTOUR [MAJOR]:
%   * The validation set is split into two GROUP-DISJOINT parts
%     (cfg.seeds.conf_split, share cfg.perc.conformal_cal_frac): val_es serves
%     the early stopping ('best-validation') and the permutation importance;
%     val_cal serves ONLY the conformal calibration (if a single validation set
%     served everything at once, the residuals of the "used" validation would
%     systematically shrink the conformal quantile and the coverage guarantee
%     would be lost). The coverage on the test set is checked against the
%     tolerance [1-alpha-0.02, 1]; the sizes of both parts go to the
%     perc_conformal CSV, to model_metrics and to the summary.
%   * With cfg.perc.ablate_nu0 a FIFTH network is additionally trained for
%     lambda_TB on 11 features (without nu0): lambda is invariant to a
%     stretching of the time axis, whereas the raw nu0 (Hz) pushes the field
%     records into extrapolation without a physical need. The file
%     trained_network_lambdaTB_nonu0.mat is stored (network + normalisation +
%     featureNames + conformal offsets + domain) and a fifth row appears in the
%     summary. The production cascade is NOT changed.
%   * EVERY network file receives a domain structure: the percentiles p0.5/p99.5
%     (plus p25/p75 for the IQR scale) of the features over the TRAIN rows of
%     the target and an alphaShape of the per-process cloud
%     {q, Ku(clipped at cfg.clip.Ku), CV_RMS} of the training processes (the
%     probe policy: alpha = 1.5*criticalAlpha; the fallback is convhulln with
%     A*x<=b). The check is performed by the lib function fp_domain_check
%     (stages 5 and 7); network files without a domain are read softly.
%   * The actual std(CV_v0) of the dataset is printed to the log - a check of
%     the informativeness of the feature (the design variable of the
%     frequency-modulating warp).
%
% PURPOSE. Training of regression networks on the dataset of stage 2:
%   Target 1 - log10(D/T): damage per second (a sanity target).
%   Target 2 - the residual log10(lambda) to the narrow-band Gaussian Bendat baseline.
%   Target 3 - the residual log10(lambda_Dirlik) to the Dirlik method.
%   Target 4 - the residual log10(lambda_TB) to the Tovo-Benasciutti method (PRODUCTION).
% The residual lambdas are computed by the SINGLE lib function
% fp_lambda_residuals from the existing columns and isolate the correction for
% bandwidth, non-Gaussianity and non-stationarity.
%
% QUALITY CONTOURS:
%   * Confidence intervals of the test metrics of all targets clustered by
%     ProcessID (95%).
%   * Split-conformal calibration on the validation set: the two-sided interval
%     yhat +/- q and the one-sided UPPER bound yhat + q_upper (insurance against
%     underestimation); the empirical coverage is verified on the test set.
%   * A pinball variant of the production network (tau=cfg.perc.pinball_tau):
%     suppression of the systematic underestimation in the upper quartile of the
%     predictions (bias of Q4); the comparison of the bias and of the share of
%     underestimation before and after is written to a table and a figure.
%   * THREE networks are stored: trained_network_DT.mat,
%     trained_network_lambda.mat and trained_network_lambdaTB.mat (production:
%     network + normalisation + conformal offsets + pinball variant) - they are
%     read by stage 5.
%
% Pipeline: loading (fp_load_dataset), integrity check, group split by ProcessID
% (fp_make_split, seed=cfg.seeds.split), exclusion of the floored rows,
% normalisation mu/sigma over train, training/evaluation through a common
% function, summary table, permutation importance, OLS ablation, signed bias,
% hold-out by the quartiles of Su/a. The hyperparameters are loaded from
% best_hparams.mat (stage 3) when cfg.perc.use_bayesopt=true.
%
% Requires the Statistics and Machine Learning Toolbox and the Deep Learning
% Toolbox.
% ADDITIONAL CONTOURS [MAJOR]:
%   * exclude_over_unit: rows with log10(D/T)>0 (a physically meaningless level)
%     are excluded from train/val/test and from the hold-out runs (symmetrically
%     to exclude_floored).
%   * Ablation +gamma_spec: a SIXTH network for lambda_TB on 13 features - a
%     check of the contribution of the irregularity factor alpha2 (without any
%     change of the production cascade); the file
%     trained_network_lambdaTB_gamma.mat carries its own domain.
%   * Seed ensemble of the production target (cfg.perc.ens_seeds): per-seed R2,
%     R2 of the ensemble mean, between-seed spread of the predictions
%     sigma_seed (a lower estimate of the epistemic uncertainty). The production
%     network remains a single one (the first seed) - stages 5/7 read it
%     directly.
%% =========================================================================

%% --- Standalone start and initialisation ---------------------------------
if nargin < 1
    addpath(fullfile(fileparts(mfilename('fullpath')), 'lib'));
    cfg = pipeline_config();
    cfg.run = fp_run_init(cfg, 'perc_standalone');
end
LG = fp_log_open(cfg, 'stage4_perceptron');
t_stage = tic;

exclude_floored  = cfg.perc.exclude_floored;
run_holdout_eval = cfg.perc.run_holdout;
split_mode = 'group_stratified';   % main run; the hold-out summary follows below
alpha_conf = cfg.perc.conformal_alpha;
tau_pin    = cfg.perc.pinball_tau;
boot_B     = cfg.perc.boot_B;

% --- Hyperparameters: configuration defaults overridden by best_hparams.mat --
hp = struct('depth', cfg.perc.arch_depth, 'width', cfg.perc.arch_width, ...
            'dropout', cfg.perc.arch_dropout, 'lr', cfg.perc.arch_lr, ...
            'L2', cfg.perc.arch_L2, 'minibatch', cfg.perc.arch_minibatch);
hp_src = 'defaults';
bh_file = fullfile(cfg.paths.data, cfg.files.best_hparams);
if cfg.perc.use_bayesopt && exist(bh_file, 'file')
    Sbp = load(bh_file); hp = Sbp.hp; hp_src = cfg.files.best_hparams;
    fp_log(LG, 'info', 'Hyperparameters loaded from %s: depth=%d width=%d dropout=%.3f LR=%.1e L2=%.1e batch=%d', ...
           bh_file, hp.depth, hp.width, hp.dropout, hp.lr, hp.L2, hp.minibatch);
elseif cfg.perc.use_bayesopt
    fp_log(LG, 'warn', '%s not found - the configuration defaults are used. Run stage 3 for optimised hyperparameters.', cfg.files.best_hparams);
end

%% 1. Loading and preparation of the data
fp_log(LG, 'info', 'PERCEPTRON %s: loading the data...', cfg.version.perceptron);
D = fp_load_dataset(cfg);
fp_log(LG, 'info', 'Data source: %s', D.source);

% --- Input features (12 of them; quantities derived from the target and gamma_spec are excluded)
featureNames = {'Su','a','b','RMS_realized','q','nu0', ...
                'Sk','Ku','CV_RMS','I_max','CV_v0','E_TC'};
X_original = [D.Su, D.a, D.b, D.RMS_realized, D.q, D.nu0, ...
              D.Sk, D.Ku, D.CV_RMS, D.I_max, D.CV_v0, D.E_TC];
Y = D.Target;                       % target 1: log10(D/T)
numFeatures = size(X_original, 2);
assert(numFeatures == numel(featureNames), 'Mismatch between the features and their names.');
fp_log(LG, 'info', 'Data loaded. X: [%d, %d], Y: [%d, 1]', size(X_original), numel(Y));
% Diagnostics of the informativeness of CV_v0 (the design variable of the warp):
fp_log(LG, 'info', ['CV_v0 over the dataset: std=%.4g, median=%.4g, q95=%.4g - ' ...
    'the feature is a design variable: the frequency-modulating warp of the time axis (fp_time_warp) modulates ' ...
    'the zero-crossing rate block by block.'], std(D.CV_v0), median(D.CV_v0), quantile(D.CV_v0, 0.95));

%% 1b. Residual targets (the single lib function - consistent with stages 3 and 5)
[Y_lambda, lam_valid] = fp_lambda_residuals('NB', D.Target, D.RMS_realized, D.nu0, D.gamma_spec, D.q, D.a, D.b);
[Y_lamDK, vDK]        = fp_lambda_residuals('DK', D.Target, D.RMS_realized, D.nu0, D.gamma_spec, D.q, D.a, D.b);
[Y_lamTB, vTB]        = fp_lambda_residuals('TB', D.Target, D.RMS_realized, D.nu0, D.gamma_spec, D.q, D.a, D.b);
fp_log(LG, 'info', 'Residual targets: invalid rows lambda=%d, lambda_DK=%d, lambda_TB=%d (out of %d).', ...
       sum(~lam_valid), sum(~vDK), sum(~vTB), numel(Y));

%% 2. Integrity check of the data (NaN/Inf)
bad = ~isfinite(X_original);
if any(bad, 'all')
    [rbad, cbad] = find(bad);
    for cc = unique(cbad)'
        first_r = rbad(find(cbad == cc, 1));
        fp_log(LG, 'error', '  ! %s: %d non-finite values (for example row %d)', featureNames{cc}, sum(cbad == cc), first_r);
    end
    error('NaN/Inf were found in the input features - see the log.');
end
assert(all(isfinite(Y)), 'NaN/Inf in the target variable Y (D/T).');
fp_log(LG, 'info', 'No NaN/Inf were found in the input features.');
isTargetLogScale = true; %#ok<NASGU>

% Histogram of the D/T target (the floor spike is visible if present)
try
    figH = figure('Position', [100 100 900 400], 'Visible', 'off');
    subplot(1,2,1); histogram(Y, 60); hold on;
    if isfield(D.meta, 'target_floor')
        xline(log10(D.meta.target_floor), 'r--', 'LineWidth', 2);
        legend('Target', sprintf('floor 10^{%d}', round(log10(D.meta.target_floor))));
    end
    title('Target variable Target\_log\_D\_T (log10)');
    xlabel('log10(D/T)'); ylabel('Count'); grid on;
    subplot(1,2,2); qqplot(Y); title('Q-Q plot of Target\_log\_D\_T'); grid on;
    fp_savefig(cfg, figH, 'perc_target_hist', ...
        'Distribution of the primary target log10(D/T) before training', 'perceptr.m', ...
        sprintf('rows=%d; floored=%d', numel(Y), sum(D.is_floored)), ...
        'Histogram and Q-Q plot of the target variable; the floor spike is absent in the highcycle regime');
    close(figH);
catch ME, fp_log(LG, 'warn', 'The target histogram was skipped (%s).', ME.message);
end

%% 3. Data splitting (GROUP-AWARE, the single lib function)
fp_log(LG, 'info', 'Splitting the data by ProcessID (mode: %s, seed=%d)...', split_mode, cfg.seeds.split);
assert(all(isfinite(D.ProcessID)), 'Invalid ProcessID.');
ProcessIDs = D.ProcessID;
[unique_pids, ia] = unique(ProcessIDs);
pid_class = D.ClassName(ia);
pid_Su = D.Su(ia);
pid_a  = D.a(ia);
fp_log(LG, 'info', 'Unique processes: %d (rows: %d)', numel(unique_pids), numel(ProcessIDs));

[idx_train, idx_val, idx_test, pids_train, pids_val, pids_test] = fp_make_split( ...
    ProcessIDs, unique_pids, pid_class, pid_Su, pid_a, split_mode, cfg.seeds.split);

assert(isempty(intersect(pids_train, pids_val)),  'ProcessID leak: train and val intersect.');
assert(isempty(intersect(pids_train, pids_test)), 'ProcessID leak: train and test intersect.');
assert(isempty(intersect(pids_val,   pids_test)), 'ProcessID leak: val and test intersect.');

%% Exclusion of the floored rows (an artefact of the target floor)
if exclude_floored
    keep = ~D.is_floored;
    n_excl = sum(~keep(idx_train)) + sum(~keep(idx_val)) + sum(~keep(idx_test));
    idx_train = idx_train(keep(idx_train));
    idx_val   = idx_val(keep(idx_val));
    idx_test  = idx_test(keep(idx_test));
    fp_log(LG, 'info', 'Floored rows excluded: %d in total. In the highcycle regime about 0 is expected.', n_excl);
else
    fp_log(LG, 'info', 'exclude_floored=false: the floored rows are kept.');
end

%% Exclusion of the rows with log10(D/T)>0 (a physically meaningless level)
excl_ou = isfield(cfg.perc, 'exclude_over_unit') && cfg.perc.exclude_over_unit;
if excl_ou
    keep_ou = ~D.is_over_unit;
    n_ou = sum(~keep_ou(idx_train)) + sum(~keep_ou(idx_val)) + sum(~keep_ou(idx_test));
    idx_train = idx_train(keep_ou(idx_train));
    idx_val   = idx_val(keep_ou(idx_val));
    idx_test  = idx_test(keep_ou(idx_test));
    fp_log(LG, 'info', 'Rows with D/T>1 (is_over_unit) excluded: %d in total.', n_ou);
else
    fp_log(LG, 'info', 'exclude_over_unit=false - the rows with D/T>1 are kept (flagged by is_over_unit).');
end
fp_log(LG, 'info', 'Processes train/val/test: %d / %d / %d', numel(pids_train), numel(pids_val), numel(pids_test));
fp_log(LG, 'info', 'Rows train/val/test:      %d / %d / %d  (%.1f%% / %.1f%% / %.1f%%)', ...
       numel(idx_train), numel(idx_val), numel(idx_test), ...
       100*numel(idx_train)/numel(ProcessIDs), 100*numel(idx_val)/numel(ProcessIDs), 100*numel(idx_test)/numel(ProcessIDs));
nonG = @(ix) mean(D.ClassName(ix) ~= 'Gaussian');
fp_log(LG, 'info', 'Share of NON-Gaussian rows (train/val/test): %.3f / %.3f / %.3f', ...
       nonG(idx_train), nonG(idx_val), nonG(idx_test));
fp_log(LG, 'info', 'Share of stationary rows  (train/val/test): %.3f / %.3f / %.3f', ...
       mean(D.Is_Stationary(idx_train)), mean(D.Is_Stationary(idx_val)), mean(D.Is_Stationary(idx_test)));

%% 3b-1. Division of the validation set: val_es / val_cal [MAJOR]
% Group-wise (by ProcessID), stratified by class and deterministic
% (cfg.seeds.conf_split). val_es serves the early stopping and the permutation
% importance; val_cal serves ONLY the conformal calibration (its residuals are
% not "used up" by the weight selection).
cal_frac = cfg.perc.conformal_cal_frac;
val_cls  = pid_class(ismember(unique_pids, pids_val));   % classes of the val processes (sorted-unique order)
rng(cfg.seeds.conf_split, 'twister');
cvc = cvpartition(val_cls, 'HoldOut', cal_frac);
pids_val_es  = pids_val(training(cvc));
pids_val_cal = pids_val(test(cvc));
assert(isempty(intersect(pids_val_es, pids_val_cal)), 'val_es and val_cal intersect - the isolation is violated.');
idx_val_es  = idx_val(ismember(ProcessIDs(idx_val), pids_val_es));
idx_val_cal = idx_val(ismember(ProcessIDs(idx_val), pids_val_cal));
fp_log(LG, 'info', 'The validation set is divided (seed=%d, cal_frac=%.2f): val_es %d processes / %d rows (early stopping, importance) | val_cal %d processes / %d rows (conformal).', ...
       cfg.seeds.conf_split, cal_frac, numel(pids_val_es), numel(idx_val_es), numel(pids_val_cal), numel(idx_val_cal));

%% 3b. OLS ablation of the features (D/T against lambda: where the explanatory power lives)
fp_log(LG, 'info', '========== OLS ablation of the features (target D/T) ==========');
tiny = 1e-30;
m_all  = -1 ./ D.b;
LR  = log10(max(D.RMS_realized,tiny));
La  = log10(max(D.a,           tiny));
Lnu = log10(max(D.nu0,         tiny));
Lg  = log10(max(D.gamma_spec,  tiny));
one = ones(size(Y));
fin = isfinite(m_all) & isfinite(D.RMS_realized) & isfinite(D.a) & isfinite(D.nu0) & ...
      isfinite(D.gamma_spec) & isfinite(D.q) & isfinite(Y) & (D.b ~= 0);
tr = false(size(Y)); tr(idx_train) = true;  tr = tr & fin;
te = false(size(Y)); te(idx_test)  = true;  te = te & fin;
Xn  = [one, LR, La, m_all, Lnu, Lg];         % load + material + spectrum
Xs  = [one, Lnu, Lg, D.q];                   % spectral features only
[r2n_tr, r2n_te] = local_ols_r2(Xn(tr,:), Y(tr), Xn(te,:), Y(te));
[r2s_tr, r2s_te] = local_ols_r2(Xs(tr,:), Y(tr), Xs(te,:), Y(te));
fp_log(LG, 'info', 'OLS load+material+spectrum:            R2(train)=%7.4f  R2(test)=%7.4f', r2n_tr, r2n_te);
fp_log(LG, 'info', 'OLS spectral features only [1,Lnu,Lg,q]: R2(train)=%7.4f  R2(test)=%7.4f', r2s_tr, r2s_te);
finL = fin & lam_valid & isfinite(Y_lambda);
trL = false(size(Y)); trL(idx_train)=true; trL = trL & finL;
teL = false(size(Y)); teL(idx_test) =true; teL = teL & finL;
[~, r2sL_te] = local_ols_r2(Xs(trL,:), Y_lambda(trL), Xs(teL,:), Y_lambda(teL));
[~, r2nL_te] = local_ols_r2(Xn(trL,:), Y_lambda(trL), Xn(teL,:), Y_lambda(teL));
fp_log(LG, 'info', 'OLS on lambda: spectrum only R2(test)=%.4f | load+material R2(test)=%.4f', r2sL_te, r2nL_te);
fp_log(LG, 'info', '  (Expectation: spectrum on lambda >> spectrum on D/T; load on lambda << load on D/T.)');

%% 4-6. TRAINING OF THE FOUR TARGETS (common function; the early stopping validation is val_es)
vfin = @(ix, v, Yv) ix(v(ix) & isfinite(Yv(ix)));   % validity filter of a target

fp_log(LG, 'info', '############ TARGET D/T (log10(D/T)) ############');
res_DT = local_train_eval(X_original, Y, idx_train, idx_val_es, idx_val_cal, idx_test, ...
                          featureNames, hp, 'D/T', false, LG, cfg.seeds.net, cfg.seeds.perm);

fp_log(LG, 'info', '############ TARGET lambda (log10 D/T - log10 D_NB/T) ############');
idxL_train   = vfin(idx_train,   lam_valid, Y_lambda);
idxL_val_es  = vfin(idx_val_es,  lam_valid, Y_lambda);
idxL_val_cal = vfin(idx_val_cal, lam_valid, Y_lambda);
idxL_test    = vfin(idx_test,    lam_valid, Y_lambda);
res_LM = local_train_eval(X_original, Y_lambda, idxL_train, idxL_val_es, idxL_val_cal, idxL_test, ...
                          featureNames, hp, 'lambda', false, LG, cfg.seeds.net, cfg.seeds.perm);

fp_log(LG, 'info', '############ TARGET lambda_Dirlik ############');
iDKtr     = vfin(idx_train,   vDK, Y_lamDK);
iDKva_es  = vfin(idx_val_es,  vDK, Y_lamDK);
iDKva_cal = vfin(idx_val_cal, vDK, Y_lamDK);
iDKte     = vfin(idx_test,    vDK, Y_lamDK);
res_DK = local_train_eval(X_original, Y_lamDK, iDKtr, iDKva_es, iDKva_cal, iDKte, ...
                          featureNames, hp, 'lambda_DK', false, LG, cfg.seeds.net, cfg.seeds.perm);

fp_log(LG, 'info', '############ TARGET lambda_TB (production) ############');
iTBtr     = vfin(idx_train,   vTB, Y_lamTB);
iTBva_es  = vfin(idx_val_es,  vTB, Y_lamTB);
iTBva_cal = vfin(idx_val_cal, vTB, Y_lamTB);
iTBte     = vfin(idx_test,    vTB, Y_lamTB);
res_TB = local_train_eval(X_original, Y_lamTB, iTBtr, iTBva_es, iTBva_cal, iTBte, ...
                          featureNames, hp, 'lambda_TB', false, LG, cfg.seeds.net, cfg.seeds.perm);

%% 5b. ABLATION OF nu0 [MAJOR]: a fifth network for lambda_TB on 11 features
res_TBn = []; feat_nonu0 = {}; X_nonu0 = [];
if cfg.perc.ablate_nu0
    fp_log(LG, 'info', '############ TARGET lambda_TB WITHOUT nu0 (ablation) ############');
    keep_f = ~strcmp(featureNames, 'nu0');
    feat_nonu0 = featureNames(keep_f);
    X_nonu0 = X_original(:, keep_f);
    fp_log(LG, 'info', ['lambda is invariant to a stretching of the time axis, while the raw nu0 (Hz) pushes the field records into ' ...
        'extrapolation without a physical need. Ablation: %d features; the same split, seed and hyperparameters.'], ...
        sum(keep_f));
    res_TBn = local_train_eval(X_nonu0, Y_lamTB, iTBtr, iTBva_es, iTBva_cal, iTBte, ...
                               feat_nonu0, hp, 'lambda_TB_nonu0', false, LG, cfg.seeds.net, cfg.seeds.perm);
    [impn_s, impn_o] = sort(res_TBn.imp, 'descend');
    fp_log(LG, 'info', 'Top 3 importances (perm, val_es) of the network without nu0: %s=%.3f  %s=%.3f  %s=%.3f', ...
           feat_nonu0{impn_o(1)}, impn_s(1), feat_nonu0{impn_o(2)}, impn_s(2), feat_nonu0{impn_o(3)}, impn_s(3));
end

%% 5c. ABLATION +gamma_spec [MAJOR]: a sixth network for lambda_TB on 13 features
% The irregularity factor gamma_spec (alpha2) modulates the rainflow/NB ratio
% directly, and its information is only partly duplicated by the pair (q, nu0),
% so the ablation checks its contribution against the 12-feature production
% input. It is symmetric to the nu0 ablation: the same split, seed and
% hyperparameters, ONLY the composition of the input changes (+1 feature). The
% production cascade is NOT changed; the network is stored in a separate file
% with ITS OWN domain (13 corridors) - optional for the field validation stage.
res_TBg = []; feat_gamma = {}; X_gamma = [];
if isfield(cfg.perc, 'ablate_gamma') && cfg.perc.ablate_gamma
    fp_log(LG, 'info', '############ TARGET lambda_TB + gamma_spec (ablation) ############');
    feat_gamma = [featureNames, {'gamma_spec'}];
    X_gamma = [X_original, D.gamma_spec];
    res_TBg = local_train_eval(X_gamma, Y_lamTB, iTBtr, iTBva_es, iTBva_cal, iTBte, ...
                               feat_gamma, hp, 'lambda_TB_gamma', false, LG, cfg.seeds.net, cfg.seeds.perm);
    [impg_s, impg_o] = sort(res_TBg.imp, 'descend');
    fp_log(LG, 'info', 'Top 3 importances (perm, val_es) of the network with gamma: %s=%.3f  %s=%.3f  %s=%.3f', ...
           feat_gamma{impg_o(1)}, impg_s(1), feat_gamma{impg_o(2)}, impg_s(2), feat_gamma{impg_o(3)}, impg_s(3));
end

%% 5d. SEED ENSEMBLE of the production target [MAJOR]
% The epistemic component of the uncertainty: lambda_TB is trained on the same
% data with additional initialisation seeds. The production network REMAINS a
% single one (the first seed cfg.perc.ens_seeds(1) == cfg.seeds.net), so the
% cascade of stages 5/7 does not change; the ensemble provides per-seed metrics,
% the R2 of the ensemble mean and the mean between-seed spread of the
% predictions sigma_seed (a lower estimate of the epistemic uncertainty).
ENS = struct('enabled', false);
if isfield(cfg.perc, 'ens_seeds') && numel(cfg.perc.ens_seeds) > 1
    es = cfg.perc.ens_seeds(:)';
    assert(es(1) == cfg.seeds.net, 'The first seed of the ensemble must equal cfg.seeds.net (the production network).');
    fp_log(LG, 'info', '############ SEED ENSEMBLE lambda_TB: %s ############', mat2str(es));
    P_ens = nan(numel(res_TB.Y_test), numel(es));
    R2_seed = nan(1, numel(es));
    P_ens(:,1) = res_TB.Y_pred;  R2_seed(1) = res_TB.m_test.R2;
    for se = 2:numel(es)
        r_e = local_train_eval(X_original, Y_lamTB, iTBtr, iTBva_es, iTBva_cal, iTBte, ...
                               featureNames, hp, '', true, LG, es(se), cfg.seeds.perm);
        P_ens(:,se) = r_e.Y_pred;  R2_seed(se) = r_e.m_test.R2;
        fp_log(LG, 'info', 'Seed %d -> test R2=%.4f RMSE=%.4f', es(se), r_e.m_test.R2, r_e.m_test.RMSE);
    end
    y_mean = mean(P_ens, 2);
    ss_res = sum((res_TB.Y_test - y_mean).^2);
    ss_tot = sum((res_TB.Y_test - mean(res_TB.Y_test)).^2);
    ENS = struct('enabled', true, 'seeds', es, 'R2_seed', R2_seed, ...
                 'R2_ens_mean', 1 - ss_res/ss_tot, ...
                 'sigma_seed_mean', mean(std(P_ens, 0, 2)), ...
                 'sigma_seed_q95',  quantile(std(P_ens, 0, 2), 0.95));
    fp_log(LG, 'info', ['Per-seed R2 = [%s]; R2 of the ensemble mean=%.4f; ' ...
           'between-seed spread of the predictions: mean=%.4f decades, q95=%.4f decades.'], ...
           strjoin(compose('%.4f', R2_seed), ', '), ENS.R2_ens_mean, ENS.sigma_seed_mean, ENS.sigma_seed_q95);
end

%% 6a. SUMMARY OVER THE TARGETS (test) + 95% intervals clustered by ProcessID
fp_log(LG, 'info', '================ SUMMARY OVER THE TARGETS (test, intervals over processes, B=%d) ================', boot_B);
summ_targets = {'D_T', res_DT; 'lambda', res_LM; 'lambda_DK', res_DK; 'lambda_TB', res_TB};
if ~isempty(res_TBn)
    summ_targets(end+1, :) = {'lambda_TB_nonu0', res_TBn};   % fifth row of the summary (nu0 ablation)
end
if ~isempty(res_TBg)
    summ_targets(end+1, :) = {'lambda_TB_gamma', res_TBg};   % sixth row of the summary (gamma ablation)
end
sum_rows = cell(size(summ_targets,1), 1);
CI_by_target = struct();
for k = 1:size(summ_targets, 1)
    tag = summ_targets{k,1}; r = summ_targets{k,2};
    CIk = fp_cluster_ci(D.ProcessID(r.idx_test), r.Y_test, r.Y_pred, boot_B, cfg.seeds.boot);
    CI_by_target.(tag) = CIk;
    if strcmp(tag, 'lambda_TB_nonu0'), fn_k = feat_nonu0;
    elseif strcmp(tag, 'lambda_TB_gamma'), fn_k = feat_gamma;
    else, fn_k = featureNames; end
    [~, itop] = max(r.imp);
    fp_log(LG, 'info', '%-16s R2=%.4f [%.4f..%.4f]  RMSE=%.4f [%.4f..%.4f]  median|err|=%.4f [%.4f..%.4f]  top feature=%s', ...
           tag, CIk.R2.point, CIk.R2.lo, CIk.R2.hi, CIk.RMSE.point, CIk.RMSE.lo, CIk.RMSE.hi, ...
           CIk.MedAE.point, CIk.MedAE.lo, CIk.MedAE.hi, fn_k{itop});
    sum_rows{k} = {tag, CIk.R2.point, CIk.R2.lo, CIk.R2.hi, CIk.RMSE.point, CIk.RMSE.lo, CIk.RMSE.hi, ...
                   CIk.MAE.point, CIk.MedAE.point, CIk.MedAE.lo, CIk.MedAE.hi, fn_k{itop}, ...
                   numel(r.idx_test), CIk.n_clusters};
end
Tsum = cell2table(vertcat(sum_rows{:}), 'VariableNames', ...
    {'target','R2','R2_lo','R2_hi','RMSE','RMSE_lo','RMSE_hi','MAE','MedAE','MedAE_lo','MedAE_hi', ...
     'top_feature','rows_test','proc_test'});
writetable(Tsum, local_res_csv(cfg, 'perc_summary_4targets'));
fp_log(LG, 'info', 'Expectation: R2(lambda_TB) <= R2(lambda_Dirlik) <= R2(lambda_Bendat) < R2(D/T); the residual R2 are > 0.');

%% 6b. Permutation importance: all targets side by side (validation)
imp_all = [res_DT.imp, res_LM.imp, res_DK.imp, res_TB.imp];
Timp = table(featureNames', imp_all(:,1), imp_all(:,2), imp_all(:,3), imp_all(:,4), ...
    'VariableNames', {'feature','dR2_DT','dR2_lambda','dR2_lambdaDK','dR2_lambdaTB'});
writetable(Timp, local_res_csv(cfg, 'perc_perm_importance'));
[~, ordU] = sort(res_LM.imp, 'descend');
fp_log(LG, 'info', '=== Permutation importance dR2 (validation), sorted by lambda ===');
for k = 1:numFeatures
    f = ordU(k);
    fp_log(LG, 'info', '  %-12s  D/T=%8.4f  lambda=%8.4f  lambda_DK=%8.4f  lambda_TB=%8.4f', ...
           featureNames{f}, imp_all(f,1), imp_all(f,2), imp_all(f,3), imp_all(f,4));
end
try
    figI = figure('Position', [80 80 900 480], 'Visible', 'off');
    bar(imp_all(ordU,:)); grid on;
    set(gca, 'XTick', 1:numFeatures, 'XTickLabel', featureNames(ordU), 'XTickLabelRotation', 45);
    ylabel('\DeltaR^2 (permutation, validation)');
    legend({'D/T','\lambda','\lambda_{DK}','\lambda_{TB}'}, 'Location', 'northeast');
    title('Permutation importance of the features for the 4 targets');
    fp_savefig(cfg, figI, 'perc_perm_importance', ...
        'Permutation importance of the 12 features for the 4 targets', 'perceptr.m', ...
        sprintf('top_lambda=%s', featureNames{ordU(1)}), ...
        'Shift of the importance from the load level (D/T) to the shape descriptors (residual lambda)');
    close(figI);
catch ME, fp_log(LG, 'warn', 'The importance figure was skipped (%s).', ME.message);
end

%% 6c. Acceptance criterion 1: self-consistency of the Bendat baseline
isG  = (D.ClassName == 'Gaussian');
mask_gs = isG & D.Is_Stationary & lam_valid & isfinite(Y_lambda);
crit1 = struct();
if any(mask_gs)
    g_sub  = D.gamma_spec(mask_gs);
    thr_nb = quantile(g_sub, 0.90);
    mask_nb = mask_gs & (D.gamma_spec >= thr_nb);
    med_abs_lam = median(abs(Y_lambda(mask_nb)));
    fp_log(LG, 'info', '=== Criterion 1 (self-consistency of the Bendat baseline) ===');
    fp_log(LG, 'info', 'Narrow-band Gaussian stationary (gamma>=%.3f, N=%d): median |lambda| = %.4f  [target: small]', ...
           thr_nb, sum(mask_nb), med_abs_lam);
    mask_bb = isG & D.Is_Stationary & lam_valid & (D.gamma_spec <= quantile(g_sub, 0.10));
    med_bb = median(Y_lambda(mask_bb));
    fp_log(LG, 'info', 'Wide-band Gaussian stationary (gamma<=%.3f): median lambda = %+.4f  [target <0: Wirsching-Light]', ...
           quantile(g_sub, 0.10), med_bb);
    crit1 = struct('gamma_thr', thr_nb, 'N_nb', sum(mask_nb), 'median_abs_lambda_nb', med_abs_lam, ...
                   'median_lambda_broadband', med_bb);
    isLN = (D.ClassName == 'Lognormal-ICDF');
    mask_ng = isLN & D.Is_Stationary & lam_valid;
    if any(mask_ng)
        crit1.median_lambda_lognormal = median(Y_lambda(mask_ng));
        fp_log(LG, 'info', 'Lognormal stationary: median lambda = %+.4f  [target >0: heavy tails + mean stress]', ...
               crit1.median_lambda_lognormal);
    end
end

%% 6d. Stratified signed bias (D/T, lambda, lambda_TB)
fp_log(LG, 'info', '=== Signed bias mean(Y-Yhat): target D/T ===');
[TbDT, qbDT] = local_bias_table(res_DT.Y_test, res_DT.Y_pred, D.Is_Stationary(res_DT.idx_test), ...
                                D.ClassName(res_DT.idx_test), LG, 'D_T');
fp_log(LG, 'info', '=== Signed bias mean(Y-Yhat): target lambda ===');
[TbLM, qbLM] = local_bias_table(res_LM.Y_test, res_LM.Y_pred, D.Is_Stationary(res_LM.idx_test), ...
                                D.ClassName(res_LM.idx_test), LG, 'lambda');
fp_log(LG, 'info', '=== Signed bias mean(Y-Yhat): target lambda_TB ===');
[TbTB, qbTB] = local_bias_table(res_TB.Y_test, res_TB.Y_pred, D.Is_Stationary(res_TB.idx_test), ...
                                D.ClassName(res_TB.idx_test), LG, 'lambda_TB');
Tbias = [TbDT; TbLM; TbTB];
writetable(Tbias, local_res_csv(cfg, 'perc_bias_by_class'));
Tq = array2table([qbDT; qbLM; qbTB], 'VariableNames', {'Q1','Q2','Q3','Q4'});
Tq.target = {'D_T'; 'lambda'; 'lambda_TB'};
writetable(Tq(:, [end 1:4]), local_res_csv(cfg, 'perc_bias_by_quartile'));

%% 6e. CONFORMAL CALIBRATION [MAJOR]
% Split-conformal calibration on the residuals of val_cal (the calibration
% validation took part neither in the early stopping nor in the weight
% selection); the coverage is checked on the test set with the tolerance
% [1-alpha-0.02, 1] - a violation is diagnosed, not hidden.
fp_log(LG, 'info', '=== Conformal calibration on val_cal (alpha=%.2f, target coverage %.0f%%, tolerance -0.02) ===', ...
       alpha_conf, 100*(1-alpha_conf));
conf_rows = cell(size(summ_targets,1), 1);
CONF = struct();
for k = 1:size(summ_targets, 1)
    tag = summ_targets{k,1}; r = summ_targets{k,2};
    Ck = fp_conformal_offsets(r.Y_cal - r.Y_pred_cal, alpha_conf);
    rt = r.Y_test - r.Y_pred;
    cov2 = mean(abs(rt) <= Ck.q_two_sided);
    covU = mean(rt <= Ck.q_upper);
    cov_ok = (cov2 >= 1 - alpha_conf - 0.02) && (covU >= 1 - alpha_conf - 0.02);
    CONF.(tag) = Ck;
    fp_log(LG, 'info', '%-16s q_two_sided=%.4f (test coverage %.3f) | q_upper=%.4f (coverage %.3f) | n_cal=%d | tolerance: %s', ...
           tag, Ck.q_two_sided, cov2, Ck.q_upper, covU, Ck.n_cal, local_tern(cov_ok, 'ok', 'VIOLATED'));
    if ~cov_ok
        fp_log(LG, 'warn', ['The interval coverage of %s is outside the tolerance [%.3f, 1] - diagnostics: too few val_cal rows? ' ...
            'a shift between the val_cal and test distributions? The quantile was NOT tuned.'], tag, 1 - alpha_conf - 0.02);
    end
    conf_rows{k} = {tag, alpha_conf, Ck.n_cal, numel(r.Y_val), numel(r.Y_cal), ...
                    Ck.q_two_sided, cov2, Ck.q_upper, covU, cov_ok};
end
Tconf = cell2table(vertcat(conf_rows{:}), 'VariableNames', ...
    {'target','alpha','n_cal','n_val_es','n_val_cal', ...
     'q_two_sided','coverage_two_sided_test','q_upper','coverage_upper_test','coverage_in_tolerance'});
writetable(Tconf, local_res_csv(cfg, 'perc_conformal'));

%% 6f. PINBALL VARIANT OF THE PRODUCTION NETWORK (suppression of the Q4 underestimation)
PIN = struct();
pin_list = cfg.perc.pinball_targets;
for pk = 1:numel(pin_list)
    key = pin_list{pk};
    switch key
        case 'D_T',       Yp = Y;        iTr=idx_train;  iVa=idx_val_es;  iCa=idx_val_cal;  iTe=idx_test;  base = res_DT;
        case 'lambda',    Yp = Y_lambda; iTr=idxL_train; iVa=idxL_val_es; iCa=idxL_val_cal; iTe=idxL_test; base = res_LM;
        case 'lambda_DK', Yp = Y_lamDK;  iTr=iDKtr;      iVa=iDKva_es;    iCa=iDKva_cal;    iTe=iDKte;     base = res_DK;
        case 'lambda_TB', Yp = Y_lamTB;  iTr=iTBtr;      iVa=iTBva_es;    iCa=iTBva_cal;    iTe=iTBte;     base = res_TB;
        otherwise
            fp_log(LG, 'warn', 'pinball_targets: unknown key %s - skipped.', key); continue;
    end
    fp_log(LG, 'info', '############ PINBALL variant of the target %s (tau=%.2f) ############', key, tau_pin);
    pres = local_train_eval(X_original, Yp, iTr, iVa, iCa, iTe, featureNames, hp, ...
                            sprintf('%s_pinball', key), false, LG, cfg.seeds.net, cfg.seeds.perm, ...
                            pinballRegressionLayer('pinball', tau_pin));
    Cp = fp_conformal_offsets(pres.Y_cal - pres.Y_pred_cal, alpha_conf);   % conformal offsets from val_cal
    % Comparison before/after: bias and share of underestimation by prediction quartile
    prow = cell(8,1); ridx = 0;
    models = {'mse', base; 'pinball', pres};
    for mm = 1:2
        rr = models{mm,2}; resid = rr.Y_test - rr.Y_pred;
        qp = quantile(rr.Y_pred, [0 .25 .5 .75 1]);
        for qb = 1:4
            m = rr.Y_pred >= qp(qb) & rr.Y_pred <= qp(qb+1);
            ridx = ridx + 1;
            prow{ridx} = {key, models{mm,1}, qb, mean(resid(m)), mean(resid(m) > 0)};
        end
        fp_log(LG, 'info', '  [%s/%s] bias Q1..Q4: %+.4f %+.4f %+.4f %+.4f | share of underestimation in Q4: %.3f | RMSE=%.4f R2=%.4f', ...
               key, models{mm,1}, ...
               cellfun(@(c) c{4}, prow(ridx-3:ridx)), mean(resid(rr.Y_pred >= qp(4)) > 0), ...
               rr.m_test.RMSE, rr.m_test.R2);
    end
    Tpin = cell2table(vertcat(prow{:}), 'VariableNames', {'target','model','quartile','bias','share_under'});
    writetable(Tpin, local_res_csv(cfg, sprintf('perc_pinball_bias_%s', key)));
    fp_log(LG, 'info', '  [%s] conformal upper bound: mse q_upper=%.4f -> pinball q_upper=%.4f', ...
           key, CONF.(key).q_upper, Cp.q_upper);
    PIN.(key) = struct('net', pres.net, 'mu', pres.mu, 'sigma', pres.sigma, ...
                       'tau', tau_pin, 'conformal', Cp, 'm_test', pres.m_test, 'table', Tpin);
    try
        figP = figure('Position', [80 80 940 400], 'Visible', 'off');
        Bm = reshape(cellfun(@(c) c{4}, prow), 4, 2);
        Sm = reshape(cellfun(@(c) c{5}, prow), 4, 2);
        subplot(1,2,1); bar(Bm); grid on;
        set(gca, 'XTickLabel', {'Q1','Q2','Q3','Q4'}); ylabel('bias mean(Y-Yhat), decades');
        legend({'MSE','pinball'}, 'Location', 'northwest'); title(sprintf('Bias by quartile of Yhat (%s)', key));
        subplot(1,2,2); bar(Sm); grid on;
        set(gca, 'XTickLabel', {'Q1','Q2','Q3','Q4'}); ylabel('share of underestimation P(Y>Yhat)');
        yline(0.5, 'k:'); legend({'MSE','pinball'}, 'Location', 'southwest'); title('Share of underestimation by quartile');
        fp_savefig(cfg, figP, sprintf('perc_pinball_%s', key), ...
            sprintf('Effect of the pinball loss (tau=%.2f) on the bias and on the share of underestimation: %s', tau_pin, key), ...
            'perceptr.m', ...
            sprintf('bias_Q4: mse=%+.4f -> pinball=%+.4f', Bm(4,1), Bm(4,2)), ...
            'Suppression of the systematic underestimation in the upper quartile of the predictions by the quantile loss');
        close(figP);
    catch ME, fp_log(LG, 'warn', 'The pinball figure was skipped (%s).', ME.message);
    end
end

%% 7. Visualisation of predicted versus true (D/T, lambda, lambda_TB)
try
    figA = local_plot_target_panels(res_DT.Y_test, res_DT.Y_pred, 'D/T (Target\_log\_D\_T)', cfg.fig.max_scatter_points);
    fp_savefig(cfg, figA, 'perc_pred_DT', 'Prediction quality of the target D/T (test)', 'perceptr.m', ...
        sprintf('R2=%.4f; RMSE=%.4f', res_DT.m_test.R2, res_DT.m_test.RMSE), ...
        'Scatter plot, error histogram and Q-Q plot of the residuals of the D/T network'); close(figA);
    figB = local_plot_target_panels(res_LM.Y_test, res_LM.Y_pred, '\lambda (residual)', cfg.fig.max_scatter_points);
    fp_savefig(cfg, figB, 'perc_pred_lambda', 'Prediction quality of the residual lambda (test)', 'perceptr.m', ...
        sprintf('R2=%.4f; RMSE=%.4f', res_LM.m_test.R2, res_LM.m_test.RMSE), ...
        'Scatter plot, error histogram and Q-Q plot of the residuals of the lambda network'); close(figB);
    figC = local_plot_target_panels(res_TB.Y_test, res_TB.Y_pred, '\lambda_{TB} (production)', cfg.fig.max_scatter_points);
    fp_savefig(cfg, figC, 'perc_pred_lambdaTB', 'Prediction quality of lambda_TB (test)', 'perceptr.m', ...
        sprintf('R2=%.4f; RMSE=%.4f', res_TB.m_test.R2, res_TB.m_test.RMSE), ...
        'Scatter plot, error histogram and Q-Q plot of the residuals of the production network lambda_TB'); close(figC);
catch ME, fp_log(LG, 'warn', 'The predicted-versus-true panels were skipped (%s).', ME.message);
end

%% 8. Hold-out summary: interpolation versus extrapolation (quartiles of Su/a, top/bottom)
holdout_rows = {};
if run_holdout_eval
    fp_log(LG, 'info', '================= HOLD-OUT BY QUARTILE (8 trainings) =================');
    ho_vars  = {'Su','a'};
    ho_dirs  = {'top','bottom'};
    for tv = 1:2
        for td = 1:2
            sm = sprintf('holdout_%s_quartile', ho_vars{tv});
            [iTr,iVa,iTe] = fp_make_split(ProcessIDs, unique_pids, pid_class, pid_Su, pid_a, ...
                                          sm, cfg.seeds.split, ho_dirs{td});
            kp = true(numel(ProcessIDs), 1);
            if exclude_floored, kp = kp & ~D.is_floored; end
            if excl_ou,         kp = kp & ~D.is_over_unit; end   % symmetrically to the main split
            iTr=iTr(kp(iTr)); iVa=iVa(kp(iVa)); iTe=iTe(kp(iTe));
            rDT = local_train_eval(X_original, Y, iTr, iVa, [], iTe, featureNames, hp, '', true, LG, cfg.seeds.net, cfg.seeds.perm);
            fp_log(LG, 'info', '%-8s %-4s %-8s R2(test)=%8.4f rows_test=%d', 'D/T', ho_vars{tv}, ho_dirs{td}, rDT.m_test.R2, numel(iTe));
            holdout_rows{end+1} = {'D_T', ho_vars{tv}, ho_dirs{td}, rDT.m_test.R2, numel(iTe)}; %#ok<AGROW>
            iTrL=iTr(lam_valid(iTr)&isfinite(Y_lambda(iTr)));
            iVaL=iVa(lam_valid(iVa)&isfinite(Y_lambda(iVa)));
            iTeL=iTe(lam_valid(iTe)&isfinite(Y_lambda(iTe)));
            rLM = local_train_eval(X_original, Y_lambda, iTrL, iVaL, [], iTeL, featureNames, hp, '', true, LG, cfg.seeds.net, cfg.seeds.perm);
            fp_log(LG, 'info', '%-8s %-4s %-8s R2(test)=%8.4f rows_test=%d', 'lambda', ho_vars{tv}, ho_dirs{td}, rLM.m_test.R2, numel(iTeL));
            holdout_rows{end+1} = {'lambda', ho_vars{tv}, ho_dirs{td}, rLM.m_test.R2, numel(iTeL)}; %#ok<AGROW>
        end
    end
    Tho = cell2table(vertcat(holdout_rows{:}), 'VariableNames', {'target','var','quartile','R2_test','rows_test'});
    writetable(Tho, local_res_csv(cfg, 'perc_holdout'));
    fp_log(LG, 'info', 'Compare with the R2 of the interpolation case: D/T=%.4f, lambda=%.4f (main run).', ...
           res_DT.m_test.R2, res_LM.m_test.R2);
end

%% 9. Saving of the production networks (they are read by stages 5 and 7)
% [MAJOR] Every network file receives a domain structure (the corridors
% p0.5/p99.5 and p25/p75 of the features over the TRAIN rows of the target; an
% alphaShape of the per-process cloud {q, Ku(clipped), CV_RMS}; the convhulln
% fallback) - the applicability check of fp_domain_check.
fp_log(LG, 'info', 'Saving the results...');
KuClip = cfg.clip.Ku;
net_DT = res_DT.net; mu_DT = res_DT.mu; sigma_DT = res_DT.sigma; conformal_DT = CONF.D_T; %#ok<NASGU>
domain = local_build_domain(D, idx_train, featureNames, X_original, KuClip); %#ok<NASGU>
save(fullfile(cfg.paths.data, cfg.files.net_DT), ...
     'net_DT', 'mu_DT', 'sigma_DT', 'featureNames', 'isTargetLogScale', 'conformal_DT', 'domain');
fp_log(LG, 'info', 'Domain of the D/T network: %s, training processes in the cloud: %d', domain.shape_kind, domain.n_proc);
net_lambda = res_LM.net; mu_lambda = res_LM.mu; sigma_lambda = res_LM.sigma; conformal_lambda = CONF.lambda; %#ok<NASGU>
domain = local_build_domain(D, idxL_train, featureNames, X_original, KuClip); %#ok<NASGU>
save(fullfile(cfg.paths.data, cfg.files.net_lambda), ...
     'net_lambda', 'mu_lambda', 'sigma_lambda', 'featureNames', 'conformal_lambda', 'domain');
net_lambdaTB = res_TB.net; mu_lambdaTB = res_TB.mu; sigma_lambdaTB = res_TB.sigma; conformal_lambdaTB = CONF.lambda_TB; %#ok<NASGU>
domain = local_build_domain(D, iTBtr, featureNames, X_original, KuClip); %#ok<NASGU>
fp_log(LG, 'info', 'Domain of the production network lambda_TB: %s, training processes in the cloud: %d', domain.shape_kind, domain.n_proc);
if isfield(PIN, 'lambda_TB')
    net_lambdaTB_pinball = PIN.lambda_TB.net; pinball_tau = PIN.lambda_TB.tau; %#ok<NASGU>
    conformal_lambdaTB_pinball = PIN.lambda_TB.conformal; %#ok<NASGU>
    save(fullfile(cfg.paths.data, cfg.files.net_lambdaTB), ...
         'net_lambdaTB', 'mu_lambdaTB', 'sigma_lambdaTB', 'featureNames', 'conformal_lambdaTB', ...
         'net_lambdaTB_pinball', 'pinball_tau', 'conformal_lambdaTB_pinball', 'domain');
else
    save(fullfile(cfg.paths.data, cfg.files.net_lambdaTB), ...
         'net_lambdaTB', 'mu_lambdaTB', 'sigma_lambdaTB', 'featureNames', 'conformal_lambdaTB', 'domain');
end
% Fifth network: lambda_TB without nu0 (network + normalisation + the
% featureNames of this network + conformal offsets from val_cal + a domain over
% 11 features).
if ~isempty(res_TBn)
    net_lambdaTB_nonu0 = res_TBn.net; %#ok<NASGU>
    mu_lambdaTB_nonu0 = res_TBn.mu; sigma_lambdaTB_nonu0 = res_TBn.sigma; %#ok<NASGU>
    conformal_lambdaTB_nonu0 = CONF.lambda_TB_nonu0; %#ok<NASGU>
    domain = local_build_domain(D, iTBtr, feat_nonu0, X_nonu0, KuClip); %#ok<NASGU>
    featureNames_full = featureNames;
    featureNames = feat_nonu0;   % in the network file featureNames describes ITS input (11 names)
    save(fullfile(cfg.paths.data, cfg.files.net_lambdaTB_nonu0), ...
         'net_lambdaTB_nonu0', 'mu_lambdaTB_nonu0', 'sigma_lambdaTB_nonu0', ...
         'featureNames', 'conformal_lambdaTB_nonu0', 'domain');
    featureNames = featureNames_full;
    fp_log(LG, 'info', 'The nu0 ablation network was saved: %s (domain: %s)', cfg.files.net_lambdaTB_nonu0, domain.shape_kind);
end

% Network of the +gamma_spec ablation: its own file with its own domain (13 corridors).
if ~isempty(res_TBg)
    net_lambdaTB_gamma = res_TBg.net; %#ok<NASGU>
    mu_lambdaTB_gamma = res_TBg.mu; sigma_lambdaTB_gamma = res_TBg.sigma; %#ok<NASGU>
    conformal_lambdaTB_gamma = CONF.lambda_TB_gamma; %#ok<NASGU>   % as for nonu0: the quantile comes from CONF, not from res_*
    domain = local_build_domain(D, iTBtr, feat_gamma, X_gamma, KuClip); %#ok<NASGU>
    featureNames_save = featureNames;   % keep the working list of 12 features
    featureNames = feat_gamma;          % in the network file featureNames describes ITS input (13 names)
    save(fullfile(cfg.paths.data, cfg.files.net_lambdaTB_gamma), ...
         'net_lambdaTB_gamma', 'mu_lambdaTB_gamma', 'sigma_lambdaTB_gamma', ...
         'conformal_lambdaTB_gamma', 'featureNames', 'domain');
    featureNames = featureNames_save;
    fp_log(LG, 'info', 'The network lambda_TB + gamma was saved: %s', cfg.files.net_lambdaTB_gamma);
end
fp_log(LG, 'info', 'Models saved: %s, %s, %s%s', cfg.files.net_DT, cfg.files.net_lambda, cfg.files.net_lambdaTB, ...
       local_tern(~isempty(res_TBn), [', ' cfg.files.net_lambdaTB_nonu0], ''));

%% 10. model_metrics.txt (human-readable summary)
fid = fopen(fullfile(cfg.paths.data, cfg.files.model_metrics), 'w');
fprintf(fid, '=== Perceptron metrics %s (four target formulations) ===\n', cfg.version.perceptron);
fprintf(fid, 'Date: %s\n', string(datetime('now','Format','yyyy-MM-dd HH:mm:ss')));
fprintf(fid, 'Features: %d | Hyperparameters (%s): depth=%d width=%d dropout=%.3f LR=%.1e L2=%.1e batch=%d\n\n', ...
        numFeatures, hp_src, hp.depth, hp.width, hp.dropout, hp.lr, hp.L2, hp.minibatch);
wm = @(name, r) fprintf(fid, ...
    ['--- Target %s (log10) ---\n         RMSE        MAE         R2\n' ...
     'Train: %9.5f %9.5f %9.5f\nVal:   %9.5f %9.5f %9.5f\nTest:  %9.5f %9.5f %9.5f\n\n'], ...
    name, r.m_train.RMSE, r.m_train.MAE, r.m_train.R2, ...
    r.m_val.RMSE, r.m_val.MAE, r.m_val.R2, r.m_test.RMSE, r.m_test.MAE, r.m_test.R2);
wm('D/T (sanity)', res_DT);
wm('lambda (Bendat)', res_LM);
wm('lambda_Dirlik', res_DK);
wm('lambda_TB (production)', res_TB);
if ~isempty(res_TBn), wm('lambda_TB without nu0 (ablation)', res_TBn); end
if ~isempty(res_TBg), wm('lambda_TB + gamma_spec (ablation)', res_TBg); end
fprintf(fid, '--- Division of the validation set (seed=%d, cal_frac=%.2f) ---\n', cfg.seeds.conf_split, cal_frac);
fprintf(fid, 'val_es (early stopping/importance): %d processes / %d rows\n', numel(pids_val_es), numel(idx_val_es));
fprintf(fid, 'val_cal (conformal only):           %d processes / %d rows\n\n', numel(pids_val_cal), numel(idx_val_cal));
fprintf(fid, '--- Test R2 with 95%% intervals clustered by ProcessID (B=%d) ---\n', boot_B);
for k = 1:size(summ_targets,1)
    tag = summ_targets{k,1}; c = CI_by_target.(tag);
    fprintf(fid, '%-10s R2=%.4f [%.4f..%.4f]  RMSE=%.4f [%.4f..%.4f]\n', ...
            tag, c.R2.point, c.R2.lo, c.R2.hi, c.RMSE.point, c.RMSE.lo, c.RMSE.hi);
end
fprintf(fid, '\n--- Conformal calibration (alpha=%.2f) ---\n', alpha_conf);
for k = 1:size(summ_targets,1)
    tag = summ_targets{k,1}; c = CONF.(tag);
    fprintf(fid, '%-10s q_two_sided=%.4f  q_upper=%.4f  (n_cal=%d)\n', tag, c.q_two_sided, c.q_upper, c.n_cal);
end
if isfield(PIN, 'lambda_TB')
    fprintf(fid, '\nPinball lambda_TB (tau=%.2f): test RMSE=%.4f R2=%.4f; q_upper=%.4f (against %.4f for MSE)\n', ...
            tau_pin, PIN.lambda_TB.m_test.RMSE, PIN.lambda_TB.m_test.R2, ...
            PIN.lambda_TB.conformal.q_upper, CONF.lambda_TB.q_upper);
end
if ENS.enabled
    fprintf(fid, '\nSeed ensemble lambda_TB: R2 per seed = [%s]; R2(ensemble)=%.4f; sigma_seed: mean=%.4f q95=%.4f decades\n', ...
            strjoin(compose('%.4f', ENS.R2_seed), ', '), ENS.R2_ens_mean, ENS.sigma_seed_mean, ENS.sigma_seed_q95);
end
fprintf(fid, '\n--- OLS ablation of D/T (test R2) ---\n');
fprintf(fid, 'load+material+spectrum: %.4f | spectrum only: %.4f\n', r2n_te, r2s_te);
fprintf(fid, 'OLS on lambda: spectrum only: %.4f | load+material: %.4f\n', r2sL_te, r2nL_te);
fclose(fid);
fp_log(LG, 'info', 'Metrics saved: %s', cfg.files.model_metrics);

%% 11. Machine-readable summary and return value
S = struct();
S.version = cfg.version.perceptron; S.hp = hp; S.hp_source = hp_src;
S.split = struct('mode', split_mode, 'seed', cfg.seeds.split, ...
                 'n_proc', [numel(pids_train), numel(pids_val), numel(pids_test)], ...
                 'n_rows', [numel(idx_train), numel(idx_val), numel(idx_test)], ...
                 'conf_split_seed', cfg.seeds.conf_split, 'conformal_cal_frac', cal_frac, ...
                 'n_val_es',  struct('proc', numel(pids_val_es),  'rows', numel(idx_val_es)), ...
                 'n_val_cal', struct('proc', numel(pids_val_cal), 'rows', numel(idx_val_cal)));
S.test = struct('DT', res_DT.m_test, 'lambda', res_LM.m_test, 'lambda_DK', res_DK.m_test, 'lambda_TB', res_TB.m_test);
S.ablate_nu0 = ~isempty(res_TBn);
if ~isempty(res_TBn), S.test.lambda_TB_nonu0 = res_TBn.m_test; end
S.ablate_gamma = ~isempty(res_TBg);
if ~isempty(res_TBg), S.test.lambda_TB_gamma = res_TBg.m_test; end
S.ensemble = ENS;
S.exclude_over_unit = excl_ou;
S.ci = CI_by_target;
S.conformal = CONF;
S.ols = struct('r2_full_te', r2n_te, 'r2_spec_te', r2s_te, 'r2_specL_te', r2sL_te, 'r2_fullL_te', r2nL_te);
S.criterion1 = crit1;
if isfield(PIN, 'lambda_TB')
    S.pinball_lambda_TB = struct('tau', tau_pin, 'm_test', PIN.lambda_TB.m_test, ...
                                 'q_upper', PIN.lambda_TB.conformal.q_upper);
end
S.elapsed_s = toc(t_stage);
fp_save_results(cfg, 'perc_summary', S);
nets_list = {cfg.files.net_DT, cfg.files.net_lambda, cfg.files.net_lambdaTB};
if ~isempty(res_TBn), nets_list{end+1} = cfg.files.net_lambdaTB_nonu0; end
if ~isempty(res_TBg), nets_list{end+1} = cfg.files.net_lambdaTB_gamma; end
R = struct('nets', {nets_list}, 'summary', S);
fp_log(LG, 'info', 'Perceptron finished in %.1f s.', S.elapsed_s);
fp_log_close(LG);
end

%% =========================================================================
% HELPER FUNCTIONS
% =========================================================================

% --- Network layers (depth/width/dropout; the final layer is replaceable - pinball)
function layers = local_build_layers(numFeatures, depth, width, dropout, final_layer)
    if nargin < 5, final_layer = regressionLayer('Name', 'regout'); end
    L = featureInputLayer(numFeatures, 'Name', 'input', 'Normalization', 'none');
    for k = 1:depth
        L = [L
             fullyConnectedLayer(width, 'Name', sprintf('fc%d',k))
             reluLayer('Name', sprintf('relu%d',k))
             dropoutLayer(dropout, 'Name', sprintf('drop%d',k))]; %#ok<AGROW>
    end
    layers = [L
              fullyConnectedLayer(1, 'Name', 'output')
              final_layer];
end

% --- Training options (selection of the best validation weights) --------------
function options = local_build_options(X_val, Y_val, lr, L2reg, miniBatch, iterPerEpoch)
    options = trainingOptions('adam', ...
        'InitialLearnRate', lr, ...
        'LearnRateSchedule', 'piecewise', ...
        'LearnRateDropFactor', 0.8, ...
        'LearnRateDropPeriod', 15, ...
        'L2Regularization', L2reg, ...
        'MaxEpochs', 100, ...
        'MiniBatchSize', miniBatch, ...
        'ValidationData', {X_val, Y_val}, ...
        'ValidationFrequency', iterPerEpoch, ...
        'ValidationPatience', 12, ...
        'OutputNetwork', 'best-validation', ...
        'Shuffle', 'every-epoch', ...
        'Verbose', false, ...
        'Plots', 'none', ...
        'ExecutionEnvironment', 'auto');
end

% --- Training + evaluation + importance for ONE target (the common path of all targets)
% The normalisation mu/sigma uses ONLY train, after the split and the exclusion
% of the floored rows. Returns the network, the metrics, the permutation
% importance, the predictions of the test set, of the early stopping validation
% (val_es -> Y_val/Y_pred_val) and of the calibration validation
% (val_cal -> Y_cal/Y_pred_cal; used only for the conformal calibration; idx_cal
% may be empty for the hold-out runs, which have no calibration). The optional
% final_layer replaces the loss function (pinballRegressionLayer) while the
% architecture, the split and the seed stay the same.
function res = local_train_eval(X_original, Yt, idx_tr, idx_va, idx_cal, idx_te, ...
        featureNames, hp, tag, quiet, LG, net_seed, perm_seed, final_layer)
    numF = size(X_original, 2);
    mu_X = mean(X_original(idx_tr, :), 1);
    sg_X = std( X_original(idx_tr, :), 0, 1); sg_X(sg_X == 0) = 1;
    zf = @(M)(M - mu_X) ./ sg_X;
    Xtr = zf(X_original(idx_tr, :)); Ytr = Yt(idx_tr);
    Xva = zf(X_original(idx_va, :)); Yva = Yt(idx_va);
    Xte = zf(X_original(idx_te, :)); Yte = Yt(idx_te);

    iterPerEpoch = max(1, floor(numel(Ytr) / hp.minibatch));
    if nargin < 14
        layers = local_build_layers(numF, hp.depth, hp.width, hp.dropout);
    else
        layers = local_build_layers(numF, hp.depth, hp.width, hp.dropout, final_layer);
    end
    options = local_build_options(Xva, Yva, hp.lr, hp.L2, hp.minibatch, iterPerEpoch);

    rng(net_seed, 'twister');                 % reproducibility of the weights/batches
    net = trainNetwork(Xtr, Ytr, layers, options);

    calc = @(yt, yp) struct('RMSE', sqrt(mean((yt-yp).^2)), ...
                            'MAE',  mean(abs(yt-yp)), ...
                            'R2',   1 - sum((yt-yp).^2)/sum((yt-mean(yt)).^2));
    yptr = predict(net, Xtr); ypva = predict(net, Xva); ypte = predict(net, Xte);
    res.m_train = calc(Ytr, yptr);
    res.m_val   = calc(Yva, ypva);
    res.m_test  = calc(Yte, ypte);

    % Permutation importance (on the early stopping validation set val_es)
    base_R2 = res.m_val.R2;
    imp = zeros(numF, 1);
    rng(perm_seed, 'twister');
    for f = 1:numF
        Xp = Xva; Xp(:, f) = Xp(randperm(size(Xp,1)), f);
        imp(f) = base_R2 - calc(Yva, predict(net, Xp)).R2;
    end
    res.imp = imp;
    res.net = net; res.mu = mu_X; res.sigma = sg_X;
    res.Y_test = Yte; res.Y_pred = ypte; res.idx_test = idx_te;
    res.Y_val = Yva; res.Y_pred_val = ypva; res.idx_val = idx_va;
    % Calibration validation: predictions of a network trained WITHOUT these rows
    if isempty(idx_cal)
        res.Y_cal = []; res.Y_pred_cal = []; res.idx_cal = [];
    else
        Xca = zf(X_original(idx_cal, :));
        res.Y_cal = Yt(idx_cal); res.Y_pred_cal = predict(net, Xca); res.idx_cal = idx_cal;
    end

    if ~quiet
        fp_log(LG, 'info', '  [%s] RMSE/MAE/R2: train %.4f/%.4f/%.4f | val %.4f/%.4f/%.4f | test %.4f/%.4f/%.4f', ...
            tag, res.m_train.RMSE, res.m_train.MAE, res.m_train.R2, ...
            res.m_val.RMSE, res.m_val.MAE, res.m_val.R2, ...
            res.m_test.RMSE, res.m_test.MAE, res.m_test.R2);
        medae = median(abs(Yte - ypte));
        fp_log(LG, 'info', '  [%s] Median |error| in log10: %.4f  | geometric error: %.3fx', tag, medae, 10^medae);
        [~, ordp] = sort(imp, 'descend');
        stxt = '';
        for k = 1:min(5, numF), stxt = [stxt sprintf('%s=%.3f ', featureNames{ordp(k)}, imp(ordp(k)))]; end %#ok<AGROW>
        fp_log(LG, 'info', '  [%s] Importance (perm): %s...', tag, stxt);
    end
end

% --- Stratified signed bias: table (class x stationary/non-stationary) + Q1..Q4
% mean(Y-Yhat) > 0 means a systematic UNDERESTIMATION (anti-conservative).
function [Tb, qb_bias] = local_bias_table(Y_true, Y_pred, is_stat, class_name, LG, tag)
    res = Y_true - Y_pred;
    cls = removecats(class_name);
    names = categories(cls);
    rows = cell(numel(names), 1);
    fp_log(LG, 'info', '%-16s %12s %12s %10s', 'class', 'stat.bias', 'nonstat.bias', 'N');
    for k = 1:numel(names)
        sel = (cls == names{k});
        sS = sel &  is_stat; sN = sel & ~is_stat;
        bS = mean(res(sS)); bN = mean(res(sN));
        fp_log(LG, 'info', '%-16s %12.4f %12.4f %10d', names{k}, bS, bN, sum(sel));
        rows{k} = {tag, names{k}, bS, bN, sum(sel)};
    end
    qp = quantile(Y_pred, [0 .25 .5 .75 1]);
    qb_bias = zeros(1, 4); qtxt = '';
    for qb = 1:4
        m = Y_pred >= qp(qb) & Y_pred <= qp(qb+1);
        qb_bias(qb) = mean(res(m));
        qtxt = [qtxt sprintf(' Q%d=%+.3f', qb, qb_bias(qb))]; %#ok<AGROW>
    end
    fp_log(LG, 'info', '  bias by prediction quartile (Q1..Q4):%s', qtxt);
    fp_log(LG, 'info', '  (A positive bias in the upper quartiles / intermittent non-stationary cases means an underestimation of the dangerous cases.)');
    Tb = cell2table(vertcat(rows{:}), 'VariableNames', {'target','class','bias_stat','bias_nonstat','N'});
end

% --- Visualisation panels of one target (returns the handle for fp_savefig) ---
%     max_pts is the cap on the DRAWN points (cfg.fig.max_scatter_points): at
%     N_samples=1e5 the test set gives about 4.7e5 rows and the scatter cloud
%     plus the Q-Q plot would take minutes to render without a cap. R2, mu,
%     sigma and the error histogram are computed on the COMPLETE data - only the
%     markers of the cloud and of the Q-Q plot are thinned (deterministically).
function fig = local_plot_target_panels(Y_test, Y_pred, ttl, max_pts)
    R2 = 1 - sum((Y_test-Y_pred).^2)/sum((Y_test-mean(Y_test)).^2);
    err = Y_pred - Y_test;
    ip = fp_thin_idx(numel(Y_test), max_pts);
    fig = figure('Position', [100, 100, 1400, 450], 'Visible', 'off');
    subplot(1,3,1);
    scatter(Y_test(ip), Y_pred(ip), 14, 'filled', 'MarkerFaceAlpha', 0.35); hold on;
    plot([min(Y_test) max(Y_test)], [min(Y_test) max(Y_test)], 'r--', 'LineWidth', 2);
    xlabel('Actual'); ylabel('Predicted');
    if numel(ip) < numel(Y_test)
        title(sprintf('%s: predicted vs actual\nR^2 = %.4f (%d of %d points shown)', ttl, R2, numel(ip), numel(Y_test)));
    else
        title(sprintf('%s: predicted vs actual\nR^2 = %.4f', ttl, R2));
    end
    grid on; axis tight;
    subplot(1,3,2);
    histogram(err, 40, 'Normalization', 'pdf');       % over the COMPLETE residuals
    xlabel('Error (log10)'); ylabel('Density');
    title(sprintf('Errors\n\\mu=%.4f, \\sigma=%.4f', mean(err), std(err))); grid on;
    subplot(1,3,3);
    qqplot(-err(ip)); title(sprintf('Q-Q plot of the residuals (%s)', ttl)); grid on;
end

% --- OLS through the backslash operator + R2 on train and test ----------------
function [r2_tr, r2_te] = local_ols_r2(Xtr, ytr, Xte, yte)
    beta = Xtr \ ytr;
    r2 = @(X, y) 1 - sum((y - X*beta).^2) / sum((y - mean(y)).^2);
    r2_tr = r2(Xtr, ytr);
    r2_te = r2(Xte, yte);
end

% --- Path of the result table of the stage ------------------------------------
function p = local_res_csv(cfg, nm)
    if ~exist(cfg.paths.results, 'dir'), mkdir(cfg.paths.results); end
    p = fullfile(cfg.paths.results, sprintf('%s_%s.csv', nm, cfg.vtag));
end

% --- OOD domain of a network [MAJOR] ------------------------------------------
%     q_lo/q_hi are the percentiles p0.5/p99.5 of the features over the TRAIN
%     rows of the target (admissibility corridors); q25/q75 give the IQR scale
%     for the magnitude of the excess in fp_domain_check. shape is an alphaShape
%     of the per-process cloud {q, min(Ku, ku_clip), CV_RMS} of the training
%     processes: the representatives of a process are its first STATIONARY row
%     (q, Ku) and its first NON-STATIONARY row (CV_RMS), as in the K3 criterion
%     of the diversity stage; the probe policy is alpha = 1.5*criticalAlpha
%     ('one-region'). If alphaShape fails, the fallback is convhulln: the
%     vertices hull_pts and the linear inequalities A*x <= b (outward facet
%     normals).
function dom = local_build_domain(D, idx_tr, feat_names, X_used, KuClip)
    dom = struct();
    dom.feat_names = feat_names;
    Xtr = X_used(idx_tr, :);
    dom.q_lo = quantile(Xtr, 0.005, 1);
    dom.q_hi = quantile(Xtr, 0.995, 1);
    dom.q25  = quantile(Xtr, 0.25,  1);
    dom.q75  = quantile(Xtr, 0.75,  1);
    dom.ku_clip = KuClip;
    pid_tr = D.ProcessID(idx_tr);
    up = unique(pid_tr);
    P3 = nan(numel(up), 3);
    for k = 1:numel(up)
        rows = idx_tr(pid_tr == up(k));
        rs_ = rows(D.Is_Stationary(rows));    % stationary row: q, Ku
        rn_ = rows(~D.Is_Stationary(rows));   % non-stationary row: CV_RMS
        if isempty(rs_), rs_ = rows; end
        if isempty(rn_), rn_ = rows; end
        P3(k,:) = [D.q(rs_(1)), min(D.Ku(rs_(1)), KuClip), D.CV_RMS(rn_(1))];
    end
    P3 = P3(all(isfinite(P3), 2), :);
    dom.n_proc = size(P3, 1);
    dom.shape_kind = 'none';
    try
        ashp = alphaShape(P3(:,1), P3(:,2), P3(:,3));
        ashp.Alpha = 1.5*criticalAlpha(ashp, 'one-region');   % policy of the probe and of the diversity stage
        dom.shape = ashp; dom.shape_kind = 'alphaShape';
    catch
        try
            K = convhulln(P3);
            vidx = unique(K(:));
            dom.hull_pts = P3(vidx, :);
            [dom.A, dom.b] = local_hull_inequalities(P3, K);
            dom.shape_kind = 'convhull';
        catch
            dom.shape_kind = 'none';   % downstream: only the corridors q_lo/q_hi
        end
    end
end

% --- Linear inequalities A*x<=b from the convhulln facets (3-D; outward normals)
function [A, b] = local_hull_inequalities(P, K)
    c0 = mean(P, 1);
    nf = size(K, 1);
    A = zeros(nf, 3); b = zeros(nf, 1);
    for f = 1:nf
        v1 = P(K(f,2),:) - P(K(f,1),:);
        v2 = P(K(f,3),:) - P(K(f,1),:);
        n = cross(v1, v2); nn = norm(n);
        if nn < eps, A(f,:) = 0; b(f) = 1; continue; end
        n = n / nn;
        if dot(n, c0 - P(K(f,1),:)) > 0, n = -n; end   % the normal points away from the centroid
        A(f,:) = n; b(f) = dot(n, P(K(f,1),:));
    end
end

% --- Ternary helper for the log lines ----------------------------------------
function s = local_tern(cond, s1, s2)
    if cond, s = s1; else, s = s2; end
end
