function R = methods_comparison(cfg)
%% =========================================================================
% methods_comparison.m - COMPARISON OF THE DAMAGE ESTIMATION METHODS
% (stage 5 of the pipeline; called by run_pipeline.m or standalone without an
% argument)
%
% PURPOSE. The main table of the study: accuracy of the classical spectral
% methods (Bendat/narrow-band, Dirlik, Tovo-Benasciutti) against the surrogate
% networks on the groups Gaussian/non-Gaussian x stationary/non-stationary. The
% error of a method in decades is
%   err = log10(D/T)_actual - log10(D/T)_method  (>0 means the method
%   UNDERESTIMATES the damage).
% For the classical methods err coincides with the residual lambda of the
% corresponding baseline and is computed by the SINGLE lib function
% fp_lambda_residuals (consistently with the perceptron stage).
%
% COMPARISON PROTOCOL [MAJOR]:
%   * When cfg.methods.restrict_to_test=true the main table is computed for ALL
%     methods on ONE AND THE SAME test set: a common validity mask (the
%     intersection of the validity masks of all included methods with the test
%     set) - the same rows, the same processes, identical N_rows/N_proc across
%     the methods inside a group (otherwise the columns would describe different
%     populations and the comparison would be incorrect). The full-data
%     classical results are kept for reference:
%     methods_full_data_table_<vtag>.csv.
%   * Paired cluster bootstrap (lib fp_paired_cluster_ci): row-wise differences
%     of |err| and signed differences for at least the pairs "TB vs TB + network
%     (lambda_TB)" and "Dirlik vs TB + network (lambda_TB)" over the 4 groups
%     plus ALL rows -> methods_paired_<vtag>.csv (median difference, 95%
%     interval, P(difference>0)). Unpaired intervals of the columns overlap
%     because of the between-process spread even when one method wins
%     systematically - the paired statistic removes that.
%   * A soft column "TB + network lambda_TB without nu0" appears when
%     trained_network_lambdaTB_nonu0.mat exists (the ablation of stage 4).
%   * Column ood_share: share of rows outside the training domain of the network
%     (fp_domain_check applied to the domain structure stored in the network
%     file; on a synthetic test set the expected value is about the share of the
%     percentile tails). Network files without a domain structure are read
%     softly: a warning and NaN in the column.
%
% STATISTICS (all with 95% intervals clustered by ProcessID, fp_median_ci): the
%   median signed error; the median |error|; the share of "unsafe
%   underestimation" P(err > cfg.methods.danger_thr) (the threshold of 0.3
%   decades corresponds to about a factor of 2 in life).
%
% OUTPUTS: results/methods_main_table_<vtag>.csv,
% results/methods_full_data_table_<vtag>.csv, results/methods_paired_<vtag>.csv,
% the stage log, a figure, results/methods_summary_<vtag>.(mat|json).
% NON-GAUSSIAN BASELINES [MAJOR]:
%   * "TB x Braccesi (Sk,Ku)" in the MAIN table: the correction of Braccesi et
%     al. (2009) is valid on all rows of the TB baseline, so the common mask is
%     not narrowed - a direct comparison of the network with the non-Gaussian
%     classical approach.
%   * The analytical Winterstein-Hermite baseline (Rayleigh/Dirlik; the mapping
%     formulae are those of the field validation stage, the moments are
%     reconstructed from the features) forms a SECOND table
%     methods_nongauss_table_<vtag>.csv on the validity submask (softening plus
%     monotonicity of the cubic): all methods are recomputed on the same submask,
%     the main table is untouched; a paired bootstrap "Winterstein-Dirlik vs the
%     production cascade" and a separate figure are produced.
%   * The test population is consistent with stage 4: when
%     cfg.perc.exclude_over_unit is set, the rows with log10(D/T)>0 are excluded
%     from idx_test.
%% =========================================================================

%% --- Standalone start and initialisation ---------------------------------
if nargin < 1
    addpath(fullfile(fileparts(mfilename('fullpath')), 'lib'));
    cfg = pipeline_config();
    cfg.run = fp_run_init(cfg, 'methods_standalone');
end
LG = fp_log_open(cfg, 'stage5_methods');
t_stage = tic;

thr   = cfg.methods.danger_thr;
bootB = cfg.methods.boot_B;
bseed = cfg.seeds.boot;
restrict_test = cfg.methods.restrict_to_test;
fp_log(LG, 'info', 'METHOD COMPARISON %s: unsafe underestimation threshold %.2f decades, bootstrap B=%d, restrict_to_test=%d', ...
       cfg.version.methods, thr, bootB, restrict_test);

%% 1. Data and errors of the classical methods
D = fp_load_dataset(cfg);
n = numel(D.Target);
fp_log(LG, 'info', 'Data source: %s (%d rows)', D.source, n);

[eNB, vNB]          = fp_lambda_residuals('NB', D.Target, D.RMS_realized, D.nu0, D.gamma_spec, D.q, D.a, D.b);
[eDK, vDK]          = fp_lambda_residuals('DK', D.Target, D.RMS_realized, D.nu0, D.gamma_spec, D.q, D.a, D.b);
[eTB, vTB, logD_TB] = fp_lambda_residuals('TB', D.Target, D.RMS_realized, D.nu0, D.gamma_spec, D.q, D.a, D.b);

%% 2. Groups Gaussian/non-Gaussian x stationary/non-stationary
isG = (D.ClassName == 'Gaussian');
grp_names = {'Gaussian, stationary', 'Gaussian, non-stationary', 'Non-Gaussian, stationary', 'Non-Gaussian, non-stationary', 'ALL rows'};
grp_masks = { isG &  D.Is_Stationary, ...
              isG & ~D.Is_Stationary, ...
             ~isG &  D.Is_Stationary, ...
             ~isG & ~D.Is_Stationary, ...
              true(n,1)};

%% 3. Network columns (the same group split as in the perceptron stage)
[unique_pids, ia] = unique(D.ProcessID);
pid_class = D.ClassName(ia); pid_Su = D.Su(ia); pid_a = D.a(ia);
[~, ~, idx_test] = fp_make_split(D.ProcessID, unique_pids, pid_class, pid_Su, pid_a, ...
                                 'group_stratified', cfg.seeds.split);
if cfg.perc.exclude_floored
    idx_test = idx_test(~D.is_floored(idx_test));
end
if isfield(cfg.perc, 'exclude_over_unit') && cfg.perc.exclude_over_unit
    idx_test = idx_test(~D.is_over_unit(idx_test));   % consistently with stage 4
    fp_log(LG, 'info', 'Rows with D/T>1 are excluded from the test population (exclude_over_unit=true).');
end
is_test = false(n,1); is_test(idx_test) = true;
fp_log(LG, 'info', 'Test sample of the networks: %d rows (%d processes), floored excluded=%d', ...
       numel(idx_test), numel(unique(D.ProcessID(idx_test))), cfg.perc.exclude_floored);

feat12 = {'Su','a','b','RMS_realized','q','nu0','Sk','Ku','CV_RMS','I_max','CV_v0','E_TC'};
X = [D.Su, D.a, D.b, D.RMS_realized, D.q, D.nu0, D.Sk, D.Ku, D.CV_RMS, D.I_max, D.CV_v0, D.E_TC];

% methods: {name, err_vec (n-by-1), valid_mask (n-by-1), ood_vec (n-by-1: NaN for the classical methods)}
methods = {};
methods(end+1,:) = {'Bendat (narrow-band)', eNB, vNB, nan(n,1)};
methods(end+1,:) = {'Dirlik',               eDK, vDK, nan(n,1)};
methods(end+1,:) = {'Tovo-Benasciutti',     eTB, vTB, nan(n,1)};

% Non-Gaussian baseline of the main table: TB times the Braccesi correction.
% lambda_nG = exp((m^1.5/pi)*((Ku-3)/5 - Sk^2/4)) (Braccesi et al., IJF 2009);
% in decades: log10 D = log10 D_TB + log10 lambda_nG. Its validity equals that
% of the TB baseline, so the common mask is NOT narrowed and the column belongs
% to the main table.
if ~isfield(cfg.methods, 'braccesi_column') || cfg.methods.braccesi_column
    lam_br = fp_braccesi_factor(D.Sk, D.Ku, -1 ./ D.b);
    err_br = D.Target - (logD_TB + log10(lam_br));
    methods(end+1,:) = {'TB x Braccesi (Sk,Ku)', err_br, vTB, nan(n,1)};
    fp_log(LG, 'info', 'The column "TB x Braccesi (Sk,Ku)" is enabled (non-Gaussian correction in the main table).');
end

f_netDT = fullfile(cfg.paths.data, cfg.files.net_DT);
name_netDT = 'Network D/T (test)';
if exist(f_netDT, 'file')
    S1 = load(f_netDT);
    yhat_DT = nan(n,1);
    Xz = (X(idx_test,:) - S1.mu_DT) ./ S1.sigma_DT;
    yhat_DT(idx_test) = predict(S1.net_DT, Xz);
    err_netDT = D.Target - yhat_DT;
    ood_DT = local_ood_vec(S1, X, feat12, idx_test, n, LG, cfg.files.net_DT);
    methods(end+1,:) = {name_netDT, err_netDT, is_test & isfinite(err_netDT), ood_DT};
    fp_log(LG, 'info', 'Column "Network D/T": %s loaded', cfg.files.net_DT);
else
    fp_log(LG, 'warn', '%s not found - the column "Network D/T" is skipped (run stage 4).', cfg.files.net_DT);
end

f_tb = fullfile(cfg.paths.data, cfg.files.net_lambdaTB);
name_prod = 'TB + network lambda_TB (test)';
if cfg.methods.production_column && exist(f_tb, 'file')
    S2 = load(f_tb);
    rows = is_test & vTB;
    lam_hat = nan(n,1);
    Xz2 = (X(rows,:) - S2.mu_lambdaTB) ./ S2.sigma_lambdaTB;
    lam_hat(rows) = predict(S2.net_lambdaTB, Xz2);
    err_prod = D.Target - (logD_TB + lam_hat);
    ood_TB = local_ood_vec(S2, X, feat12, idx_test, n, LG, cfg.files.net_lambdaTB);
    methods(end+1,:) = {name_prod, err_prod, rows & isfinite(err_prod), ood_TB};
    fp_log(LG, 'info', 'Column "TB + network lambda_TB": %s loaded (production cascade)', cfg.files.net_lambdaTB);
    if isfield(S2, 'conformal_lambdaTB')
        fp_log(LG, 'info', '  conformal upper bound of the cascade: log10(D/T) <= logD_TB + lambda_hat + %.4f (coverage >= %.0f%%)', ...
               S2.conformal_lambdaTB.q_upper, 100*(1 - S2.conformal_lambdaTB.alpha));
    end
elseif cfg.methods.production_column
    fp_log(LG, 'warn', '%s not found - the production column is skipped (run stage 4).', cfg.files.net_lambdaTB);
end

% Soft ablation column: lambda_TB without nu0
f_nn = fullfile(cfg.paths.data, cfg.files.net_lambdaTB_nonu0);
name_nonu0 = 'TB + network lambda_TB without nu0 (test)';
if exist(f_nn, 'file')
    S3 = load(f_nn);
    [tf, colmap] = ismember(S3.featureNames, feat12);
    assert(all(tf), 'The featureNames of the network without nu0 are not found among the dataset features.');
    rows = is_test & vTB;
    lam_nn = nan(n,1);
    Xz3 = (X(rows, colmap) - S3.mu_lambdaTB_nonu0) ./ S3.sigma_lambdaTB_nonu0;
    lam_nn(rows) = predict(S3.net_lambdaTB_nonu0, Xz3);
    err_nonu0 = D.Target - (logD_TB + lam_nn);
    ood_NN = local_ood_vec(S3, X(:, colmap), S3.featureNames, idx_test, n, LG, cfg.files.net_lambdaTB_nonu0);
    methods(end+1,:) = {name_nonu0, err_nonu0, rows & isfinite(err_nonu0), ood_NN};
    fp_log(LG, 'info', 'Column "TB + network lambda_TB without nu0": %s loaded (nu0 ablation)', cfg.files.net_lambdaTB_nonu0);
else
    fp_log(LG, 'info', '%s not found - the nu0 ablation column is skipped (soft dependency).', cfg.files.net_lambdaTB_nonu0);
end
nm = size(methods, 1);

%% 3b. Common validity mask [MAJOR]
% Main table: all methods on THE SAME rows -> the intersection of the validity
% masks of all included methods; with restrict_to_test it is additionally
% intersected with the test set.
common_valid = true(n,1);
for m = 1:nm, common_valid = common_valid & methods{m,3}; end
if restrict_test
    common_valid = common_valid & is_test;
end
for m = 1:nm
    dropped = sum(methods{m,3} & ~common_valid);
    fp_log(LG, 'info', 'Method "%s": valid on %d rows, of which dropped by the intersection/test restriction: %d', ...
           methods{m,1}, sum(methods{m,3}), dropped);
end
fp_log(LG, 'info', 'Common population of the main table: %d rows, %d processes (the same for ALL methods).', ...
       sum(common_valid), numel(unique(D.ProcessID(common_valid))));

%% 4. Main table: groups x methods, statistics with clustered intervals
fp_log(LG, 'info', '================== MAIN TABLE (error, decades; >0 means underestimation) ==================');
rows_out = {};
for g = 1:numel(grp_names)
    for m = 1:nm
        if restrict_test
            mask = grp_masks{g} & common_valid;      % one population per group
        else
            mask = grp_masks{g} & methods{m,3};      % unrestricted mode (for comparison)
        end
        if ~any(mask), continue; end
        ev  = methods{m,2}(mask);
        pid = D.ProcessID(mask);
        CI = fp_median_ci(pid, ev, bootB, bseed, thr);
        oodv = methods{m,4}(mask);
        ood_share = mean(oodv(isfinite(oodv)));
        if all(~isfinite(oodv)), ood_share = NaN; end
        fp_log(LG, 'info', '%-18s | %-28s | med=%+.3f [%+.3f..%+.3f] | |med|=%.3f [%.3f..%.3f] | P(>%g)=%.3f [%.3f..%.3f] | ood=%.3f | N=%d/%d', ...
               grp_names{g}, methods{m,1}, ...
               CI.median.point, CI.median.lo, CI.median.hi, ...
               CI.median_abs.point, CI.median_abs.lo, CI.median_abs.hi, ...
               thr, CI.share_gt.point, CI.share_gt.lo, CI.share_gt.hi, ...
               ood_share, CI.n_rows, CI.n_clusters);
        rows_out{end+1} = {grp_names{g}, methods{m,1}, CI.n_rows, CI.n_clusters, ...
                           CI.median.point, CI.median.lo, CI.median.hi, ...
                           CI.median_abs.point, CI.median_abs.lo, CI.median_abs.hi, ...
                           CI.share_gt.point, CI.share_gt.lo, CI.share_gt.hi, ood_share}; %#ok<AGROW>
    end
end
Tmain = cell2table(vertcat(rows_out{:}), 'VariableNames', ...
    {'group','method','N_rows','N_proc', ...
     'median_signed','median_lo','median_hi', ...
     'median_abs','median_abs_lo','median_abs_hi', ...
     'danger_share','danger_lo','danger_hi','ood_share'});
main_csv = local_res_csv(cfg, 'methods_main_table');
writetable(Tmain, main_csv);
fp_log(LG, 'info', 'Main table -> %s', main_csv);
% Acceptance check: inside a group N_rows/N_proc are equal for all methods
if restrict_test
    for g = 1:numel(grp_names)
        gr = strcmp(Tmain.group, grp_names{g});
        assert(numel(unique(Tmain.N_rows(gr))) <= 1 && numel(unique(Tmain.N_proc(gr))) <= 1, ...
            'N_rows/N_proc differ between the methods in the group "%s".', grp_names{g});
    end
    fp_log(LG, 'info', 'Acceptance check passed - N_rows/N_proc are identical across the methods inside every group.');
end

%% 4b. Full-data classical results (for reference)
if restrict_test
    fp_log(LG, 'info', '--- Full-data classical results (ALL rows; reference table) ---');
    rows_fd = {};
    for g = 1:numel(grp_names)
        for m = 1:3
            mask = grp_masks{g} & methods{m,3};
            if ~any(mask), continue; end
            CI = fp_median_ci(D.ProcessID(mask), methods{m,2}(mask), bootB, bseed, thr);
            rows_fd{end+1} = {grp_names{g}, methods{m,1}, CI.n_rows, CI.n_clusters, ...
                              CI.median.point, CI.median.lo, CI.median.hi, ...
                              CI.median_abs.point, CI.median_abs.lo, CI.median_abs.hi, ...
                              CI.share_gt.point, CI.share_gt.lo, CI.share_gt.hi}; %#ok<AGROW>
        end
    end
    Tfd = cell2table(vertcat(rows_fd{:}), 'VariableNames', ...
        {'group','method','N_rows','N_proc', ...
         'median_signed','median_lo','median_hi', ...
         'median_abs','median_abs_lo','median_abs_hi', ...
         'danger_share','danger_lo','danger_hi'});
    fd_csv = local_res_csv(cfg, 'methods_full_data_table');
    writetable(Tfd, fd_csv);
    fp_log(LG, 'info', 'Full-data classical results -> %s', fd_csv);
end

%% 4c. Paired comparisons [MAJOR]: cluster bootstrap of the differences
% d_abs = |err_1| - |err_2| (>0 means method 2 is more accurate); d_sgn = err_1 - err_2.
pairs = {};
mnames = methods(:,1)';
if any(strcmp(mnames, name_prod))
    pairs(end+1,:) = {'Tovo-Benasciutti', name_prod};
    pairs(end+1,:) = {'Dirlik',           name_prod};
    if any(strcmp(mnames, 'TB x Braccesi (Sk,Ku)'))
        pairs(end+1,:) = {'TB x Braccesi (Sk,Ku)', name_prod};   % non-Gaussian baseline
    end
    if any(strcmp(mnames, name_nonu0))
        pairs(end+1,:) = {name_prod, name_nonu0};   % sensitivity of the nu0 ablation
    end
end
paired_csv = '';
if ~isempty(pairs)
    fp_log(LG, 'info', '=========== PAIRED COMPARISONS (d|err|>0 means method 2 is more accurate; cluster bootstrap) ===========');
    prow = {};
    for pp = 1:size(pairs,1)
        i1 = find(strcmp(mnames, pairs{pp,1}), 1);
        i2 = find(strcmp(mnames, pairs{pp,2}), 1);
        for g = 1:numel(grp_names)
            mask = grp_masks{g} & common_valid;     % the pairs use the common population
            if sum(mask) < 10, continue; end
            CIp = fp_paired_cluster_ci(D.ProcessID(mask), methods{i1,2}(mask), methods{i2,2}(mask), bootB, bseed);
            fp_log(LG, 'info', '%-18s | %s vs %s | d|err| med=%+.4f [%+.4f..%+.4f] | P(d>0)=%.3f [%.3f..%.3f] | N=%d/%d', ...
                   grp_names{g}, pairs{pp,1}, pairs{pp,2}, ...
                   CIp.dabs.point, CIp.dabs.lo, CIp.dabs.hi, ...
                   CIp.p_dabs_gt0.point, CIp.p_dabs_gt0.lo, CIp.p_dabs_gt0.hi, ...
                   CIp.n_rows, CIp.n_clusters);
            prow{end+1} = {grp_names{g}, pairs{pp,1}, pairs{pp,2}, CIp.n_rows, CIp.n_clusters, ...
                           CIp.dabs.point, CIp.dabs.lo, CIp.dabs.hi, ...
                           CIp.p_dabs_gt0.point, CIp.p_dabs_gt0.lo, CIp.p_dabs_gt0.hi, ...
                           CIp.dsgn.point, CIp.dsgn.lo, CIp.dsgn.hi, ...
                           CIp.p_dsgn_gt0.point, CIp.p_dsgn_gt0.lo, CIp.p_dsgn_gt0.hi}; %#ok<AGROW>
        end
    end
    Tpair = cell2table(vertcat(prow{:}), 'VariableNames', ...
        {'group','method_1','method_2','N_rows','N_proc', ...
         'dabs_median','dabs_lo','dabs_hi', ...
         'p_dabs_gt0','p_dabs_gt0_lo','p_dabs_gt0_hi', ...
         'dsgn_median','dsgn_lo','dsgn_hi', ...
         'p_dsgn_gt0','p_dsgn_gt0_lo','p_dsgn_gt0_hi'});
    paired_csv = local_res_csv(cfg, 'methods_paired');
    writetable(Tpair, paired_csv);
    fp_log(LG, 'info', 'Paired comparisons -> %s', paired_csv);
else
    fp_log(LG, 'warn', 'There are no network columns - the paired comparisons are skipped (run stage 4).');
end

%% 4d. Analytical Winterstein-Hermite: a SEPARATE table on the submask
% The mapping formulae are identical to the 'hermite' branch of the field
% validation stage (fp_wint_damage); the moments of the carrier are
% reconstructed from the features of the row. The range of validity (softening
% Ku>=3 plus monotonicity of the cubic c3^2<3c4) narrows the population, so the
% mask of the main table is NOT touched: a SECOND table
% methods_nongauss_table_<vtag>.csv is computed, in which ALL methods are
% recomputed on the same submask mask2 = common_valid & W.valid (comparability
% inside the table).
nongauss_csv = '';
if isfield(cfg.methods, 'wint_analytic') && cfg.methods.wint_analytic
    Pw = struct('da', cfg.methods.wint_da, 'a_max', cfg.methods.wint_a_max);
    W = fp_wint_hermite_analytic(D.RMS_realized, D.nu0, D.gamma_spec, D.q, ...
                                 D.Sk, D.Ku, D.a, D.b, Pw);
    err_wray = D.Target - W.logDT_ray;
    err_wdk  = D.Target - W.logDT_dk;
    mask2_all = common_valid & W.valid;
    fp_log(LG, 'info', ['The analytical Winterstein baseline is valid on %.1f%% of the rows of the common mask ' ...
           '(softening + monotonicity; Dirlik guard: %.2f%% of the rows); submask: %d rows / %d processes.'], ...
           100*mean(W.valid(common_valid)), 100*W.share_dirlik_guard, ...
           sum(mask2_all), numel(unique(D.ProcessID(mask2_all))));
    meth2 = [methods; ...
             {'Winterstein-Hermite + Rayleigh (analytical)',  err_wray, W.valid, nan(n,1)}; ...
             {'Winterstein-Hermite + Dirlik (analytical)', err_wdk,  W.valid, nan(n,1)}];
    rows_ng = {};
    for g = 1:numel(grp_names)
        maskg = grp_masks{g} & mask2_all;
        if sum(maskg) < 10, continue; end
        for m = 1:size(meth2, 1)
            ev = meth2{m,2}(maskg);
            CI = fp_median_ci(D.ProcessID(maskg), ev, bootB, bseed, thr);
            rows_ng{end+1} = {grp_names{g}, meth2{m,1}, CI.n_rows, CI.n_clusters, ...
                              CI.median.point, CI.median.lo, CI.median.hi, ...
                              CI.median_abs.point, CI.median_abs.lo, CI.median_abs.hi, ...
                              CI.share_gt.point, CI.share_gt.lo, CI.share_gt.hi}; %#ok<AGROW>
        end
    end
    Tng = cell2table(vertcat(rows_ng{:}), 'VariableNames', ...
        {'group','method','N_rows','N_proc', ...
         'median_signed','median_lo','median_hi', ...
         'median_abs','median_abs_lo','median_abs_hi', ...
         'danger_share','danger_lo','danger_hi'});
    nongauss_csv = local_res_csv(cfg, 'methods_nongauss_table');
    writetable(Tng, nongauss_csv);
    fp_log(LG, 'info', 'Table of the non-Gaussian baselines (Winterstein submask) -> %s', nongauss_csv);
    if any(strcmp(mnames, name_prod)) && sum(mask2_all) >= 10
        i_pr = find(strcmp(meth2(:,1)', name_prod), 1);
        i_wd = size(meth2, 1);                        % the Dirlik branch is the last one
        CIw = fp_paired_cluster_ci(D.ProcessID(mask2_all), meth2{i_wd,2}(mask2_all), ...
                                   meth2{i_pr,2}(mask2_all), bootB, bseed);
        fp_log(LG, 'info', ['Paired (submask, ALL rows): Winterstein-Dirlik vs the production cascade: ' ...
               'd|err| med=%+.4f [%+.4f..%+.4f], P(d>0)=%.3f, N=%d/%d'], ...
               CIw.dabs.point, CIw.dabs.lo, CIw.dabs.hi, CIw.p_dabs_gt0.point, CIw.n_rows, CIw.n_clusters);
    end
    try
        errv2 = []; glab2 = {}; mlab2 = {};
        stepw = max(1, floor(n/2e5));
        idx_show = [3, size(meth2,1)-1, size(meth2,1)];    % TB plus both Winterstein branches
        for g = 1:4
            maskg = grp_masks{g} & mask2_all;
            for m = idx_show
                ev = meth2{m,2}(maskg); ev = ev(1:stepw:end);
                errv2 = [errv2; ev]; %#ok<AGROW>
                glab2 = [glab2; repmat(grp_names(g), numel(ev), 1)]; %#ok<AGROW>
                mlab2 = [mlab2; repmat(meth2(m,1), numel(ev), 1)]; %#ok<AGROW>
            end
        end
        figW = figure('Position', [60 60 1100 460], 'Visible', 'off');
        try
            boxchart(categorical(glab2, grp_names(1:4)), errv2, 'GroupByColor', categorical(mlab2), 'MarkerStyle', 'none');
            legend('Location', 'northwest');
        catch
            boxplot(errv2, strcat(glab2, ' | ', mlab2), 'Symbol', '', 'LabelOrientation', 'inline');
        end
        yline(0, 'k-'); yline(thr, 'r--');
        ylabel('err = log_{10}(D/T)_{actual} - log_{10}(D/T)_{method}, decades'); grid on;
        title('Non-Gaussian baselines (Winterstein submask): TB against the two analytical branches');
        fp_savefig(cfg, figW, 'methods_wint_box', ...
            'Errors of the analytical Winterstein baseline (Rayleigh/Dirlik) against TB', 'methods_comparison.m', ...
            sprintf('mask2=%d rows; dirlik_guard=%.2f%%', sum(mask2_all), 100*W.share_dirlik_guard), ...
            'The Winterstein baseline is computed on the monotonicity submask, so the mask of the main table is not narrowed');
        close(figW);
    catch ME
        fp_log(LG, 'warn', 'The Winterstein figure was skipped (%s).', ME.message);
    end
end

%% 5. Figure: distribution of the errors of the classical methods by group
try
    ncls = 3 + double(any(strcmp(methods(:,1)', 'TB x Braccesi (Sk,Ku)')));  % classical methods plus Braccesi
    errv = []; glab = {}; mlab = {};
    step = max(1, floor(n/2e5));       % subsampling for the figure
    for g = 1:4
        for m = 1:ncls
            if restrict_test, mask = grp_masks{g} & common_valid;
            else,             mask = grp_masks{g} & methods{m,3}; end
            ev = methods{m,2}(mask); ev = ev(1:step:end);
            errv = [errv; ev]; %#ok<AGROW>
            glab = [glab; repmat(grp_names(g), numel(ev), 1)]; %#ok<AGROW>
            mlab = [mlab; repmat(methods(m,1), numel(ev), 1)]; %#ok<AGROW>
        end
    end
    figB = figure('Position', [60 60 1100 460], 'Visible', 'off');
    try
        boxchart(categorical(glab, grp_names(1:4)), errv, 'GroupByColor', categorical(mlab), 'MarkerStyle', 'none');
        legend('Location', 'northwest');
    catch
        boxplot(errv, strcat(glab, ' | ', mlab), 'Symbol', '', 'LabelOrientation', 'inline');
    end
    yline(0, 'k-'); yline(thr, 'r--');
    ylabel('err = log_{10}(D/T)_{actual} - log_{10}(D/T)_{method}, decades'); grid on;
    title('Errors of the classical spectral methods by group (the unsafe underestimation threshold is dashed)');
    fp_savefig(cfg, figB, 'methods_error_box', ...
        'Distributions of the errors of Bendat/Dirlik/TB/Braccesi over the 4 groups', 'methods_comparison.m', ...
        sprintf('danger_thr=%.2f; N_plot=%d; restrict_to_test=%d', thr, numel(errv), restrict_test), ...
        'Systematic underestimation by the classical methods on non-Gaussian non-stationary regimes');
    close(figB);
catch ME
    fp_log(LG, 'warn', 'The distribution figure was skipped (%s).', ME.message);
end

%% 6. Machine-readable summary and return value
S = struct();
S.version = cfg.version.methods;
S.danger_thr = thr; S.boot_B = bootB;
S.restrict_to_test = restrict_test;
S.methods = methods(:,1)';
S.groups = grp_names;
S.table_csv = main_csv;
S.paired_csv = paired_csv;
S.nongauss_csv = nongauss_csv;
S.common_rows = sum(common_valid);
S.common_procs = numel(unique(D.ProcessID(common_valid)));
% Compact copy of the key numbers: non-Gaussian non-stationary (the headline row)
g4rows = strcmp(Tmain.group, grp_names{4});
S.nongauss_nonstat = table2struct(Tmain(g4rows, :));
S.elapsed_s = toc(t_stage);
fp_save_results(cfg, 'methods_summary', S);
R = struct('table', main_csv, 'summary', S);
fp_log(LG, 'info', 'Method comparison finished in %.1f s.', S.elapsed_s);
fp_log_close(LG);
end

%% --- OOD vector of the test rows from the domain stored in the network file --
%     Returns n-by-1: 1/0 on the test rows, NaN outside the test set; when the
%     network file has no domain structure, a warning is logged and a vector of
%     NaN is returned (such networks do not break the stage).
function ood = local_ood_vec(Snet, Xcols, feat_names, idx_test, n, LG, fname)
    ood = nan(n, 1);
    if ~isfield(Snet, 'domain')
        fp_log(LG, 'warn', '%s has no domain structure - the column ood_share is NaN.', fname);
        return;
    end
    try
        OC = fp_domain_check(Xcols(idx_test, :), feat_names, Snet.domain);
        ood(idx_test) = double(OC.is_ood);
        fp_log(LG, 'info', '%s - share of OOD rows on the test set: %.4f (shape: %s; on a synthetic test set it is expected to be small).', ...
               fname, mean(OC.is_ood), OC.shape_kind);
    catch ME
        fp_log(LG, 'warn', 'The domain check of %s was not performed (%s) - ood_share is NaN.', fname, ME.message);
    end
end

%% --- Path of the result table of the stage ----------------------------------
function p = local_res_csv(cfg, nm)
    if ~exist(cfg.paths.results, 'dir'), mkdir(cfg.paths.results); end
    p = fullfile(cfg.paths.results, sprintf('%s_%s.csv', nm, cfg.vtag));
end
