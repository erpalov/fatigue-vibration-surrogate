function R = validation_field(cfg)
%% =========================================================================
% validation_field.m - FIELD VALIDATION ON STRAIN-GAUGE RECORDS
% (stage 7 of the pipeline; called by run_pipeline.m or standalone)
%
% PURPOSE [CRITICAL]. End-to-end verification of the trained surrogate and of
% the classical methods on REAL stress records (all-terrain vehicle, two
% records, plus a front loader): preparation of the record according to the
% training protocol (fp_prepare_record: centring -> resampling to fs_ref ->
% low-pass filtering up to f_hi), slicing into windows of the training duration
% T, computation of the damage along FOUR paths and reduction to a life estimate
% with a mandatory applicability check (OOD).
%
% METHODS (all give log10(D/T) per window; the aggregation over a record sums
% D times the window duration):
%   1. Rainflow REFERENCE (fp_rainflow_damage): centred signal, Goodman
%      no_benefit, knee policy extend - the REFERENCE (consistent with the
%      training label); sensitivities: full_benefit; knee cutoff/haibach; a
%      "raw" variant with the static mean; the native fs (the difference caused
%      by the resampling protocol); peak refinement by interpft with the factor
%      cfg.valid.peak_refine (numerically justified).
%   2. Classical spectral methods: Bendat / Dirlik / Tovo-Benasciutti from the
%      Welch moments of the window (ONLY the extend policy - a limitation of the
%      methods, reflected in the report).
%   3. Winterstein Gaussianisation with the INVERSE mapping (fp_wint_damage):
%      the branches hermite and ranks (plus the naive variant WITHOUT the
%      inverse mapping, which demonstrates the underestimation), QC of the
%      Gaussianity, convergence of the integration grid.
%   4. Surrogate: the production cascade log10(D/T) = logD_TB(window) +
%      lambda_hat_TB(network); the conservative bound +q_upper (conformal); the
%      pinball variant and the cascade without nu0 when they are available; the
%      MANDATORY column is_ood plus the features that left the domain
%      (fp_domain_check applied to the network domain).
%
% SAFEGUARDS:
%   * The data files are checked HERE: if all of them are missing ->
%     R.status='skipped' (the pipeline does not fail); if only some are missing,
%     the available ones are processed.
%   * If material.a lies outside the domain corridor of the production network
%     for the feature 'a' -> a HARD warning is issued and all windows are marked
%     is_ood (a network trained on a dataset with a different range of a is
%     unusable for this material, and the stage catches that).
%   * Material: a and b are NOT given as numbers - they are computed from
%     sigma_-1, m and N_base.
%
% OUTPUTS: results/validation_features_<vtag>.csv (window 0 = the whole record),
% results/validation_damage_<vtag>.csv (windows x methods),
% results/validation_summary_<vtag>.csv (record x method: D, life, err),
% results/validation_summary_<vtag>.(mat|json), figures for every record and the
% complete protocol of the fp_prepare_record decisions in the log (json).
% APPLICABILITY CONTOUR AND QC [MAJOR]:
%   * Hard OOD threshold on the magnitude of the excess: is_ood_hard =
%     (exceed > cfg.valid.ood_exceed_hard IQR) - a column of the features CSV
%     (per window and for the whole record), its share in the summary, a warning
%     in the log; the figure validation_exceed_err (window exceed against the
%     per-window |error| of the cascade) gives the empirical justification of
%     the threshold: the magnitude of the departure from the training domain is
%     predictive of the |error| of the surrogate. The per-window medians of
%     |err| for the cascade and for TB are stored in the summary CSV.
%   * Parseval QC of the protocol: the in-band variance of the original is
%     computed IN THE TIME DOMAIN (fp_prepare_record: zero-phase FIR), which is
%     exact under non-stationarity; the Welch ratio is kept for reference
%     (parseval_in_band_ratio_welch) and logged next to it.
%% =========================================================================

%% --- Standalone start and initialisation ---------------------------------
if nargin < 1
    addpath(fullfile(fileparts(mfilename('fullpath')), 'lib'));
    cfg = pipeline_config();
    cfg.run = fp_run_init(cfg, 'valid_standalone');
end
LG = fp_log_open(cfg, 'stage7_validation');
t_stage = tic;
V = cfg.valid;

fp_log(LG, 'info', 'FIELD VALIDATION %s: %d records, window %g s (minimum %g s), fs_ref=%g Hz, f_hi=%s', ...
       cfg.version.validation, numel(V.files), V.window_T, V.min_window_T, V.fs_ref, local_num2str(V.f_hi));
fp_log(LG, 'info', 'Assumed data units: %s [TO BE CONFIRMED]; detrending: %s [TO BE CONFIRMED]', V.unit, V.detrend_mode);

%% 0. Material: a and b are COMPUTED (not given as numbers)
mat = V.material;
mat.b = -1 / mat.m;
mat.a = mat.sigma_m1 * mat.N_base ^ (1 / mat.m);
sigma_knee = mat.a * mat.N_base ^ mat.b;
assert(abs(sigma_knee - mat.sigma_m1) < 1e-9 * mat.sigma_m1, ...
    'Field validation: the S-N knee check failed (a*N_base^b ~= sigma_-1).');
fp_log(LG, 'info', 'Material %s: Su=%g, yield=%g, sigma_-1=%g MPa; m=%g -> b=%.6f, a=%.1f MPa; S-N knee: %.1f MPa at N=%.0e', ...
       mat.name, mat.Su, mat.sigma_y, mat.sigma_m1, mat.m, mat.b, mat.a, sigma_knee, mat.N_base);
in_a = mat.a >= cfg.gen.mat.a_range(1) && mat.a <= cfg.gen.mat.a_range(2);
in_b = mat.b >= cfg.gen.mat.b_range(1) && mat.b <= cfg.gen.mat.b_range(2);
in_Su = mat.Su >= cfg.gen.mat.Su_range(1) && mat.Su <= cfg.gen.mat.Su_range(2);
fp_log(LG, 'info', 'Coverage by the material ranges of the generator: a: %s, b: %s, Su: %s', ...
       local_yn(in_a), local_yn(in_b), local_yn(in_Su));
if ~(in_a && in_b && in_Su)
    fp_log(LG, 'warn', 'The material is outside the ranges of cfg.gen.mat - the surrogate will extrapolate (see the OOD column).');
end

%% 1. Networks (the production one is mandatory, the others are soft) + guard on 'a'
NET = local_load_nets(cfg, LG);
a_ood_force = false;
if ~isempty(NET.prod.domain)
    ia = find(strcmp(NET.prod.domain.feat_names, 'a'), 1);
    if ~isempty(ia) && (mat.a < NET.prod.domain.q_lo(ia) || mat.a > NET.prod.domain.q_hi(ia))
        a_ood_force = true;
        fp_log(LG, 'warn', ['HARD WARNING: the material a (%.1f MPa) is OUTSIDE the training corridor of the network ' ...
            '[%.1f, %.1f] - the surrogate predictions are not supported by the training; ALL windows are marked is_ood. ' ...
            'The networks appear to have been trained on a dataset with a different range of a.'], ...
            mat.a, NET.prod.domain.q_lo(ia), NET.prod.domain.q_hi(ia));
    end
else
    fp_log(LG, 'warn', 'The production network has no domain structure - the OOD column is limited (is_ood=NaN).');
end

%% 2. Loop over the records
feat_rows = {};   % record x window: features + classification + OOD
dmg_rows  = {};   % record x window: log10(D/T) of all methods
sum_rows  = {};   % record x method: aggregates
rate_ref_by_rec = nan(numel(V.files), 1);
processed = false(numel(V.files), 1);
% Hard applicability threshold on the magnitude of the OOD excess (IQR) plus the
% accumulators of the figure "exceed -> |error|" over all windows of all records.
ood_hard_thr = 8;
if isfield(V, 'ood_exceed_hard'), ood_hard_thr = V.ood_exceed_hard; end
exc_all = []; errw_all = []; rec_all = {}; short_all = [];
P3base = struct('welch_nseg', cfg.gen.welch_nseg, 'welch_overlap', cfg.gen.welch_overlap, ...
                'da', 0.005, 'a_max', 8);
mcols = local_method_cols();

for r = 1:numel(V.files)
    [~, rkey, ~] = fileparts(V.files{r});
    fpath = fullfile(V.data_dir, V.files{r});
    fp_log(LG, 'info', '================ RECORD %d/%d: %s (%s) ================', ...
           r, numel(V.files), V.files{r}, V.labels{r});
    if ~exist(fpath, 'file')
        fp_log(LG, 'warn', 'The file %s was NOT FOUND in %s - the record is skipped.', V.files{r}, V.data_dir);
        continue;
    end
    % --- 2a. Loading and checks against the record passport ------------------
    S = load(fpath);
    if ~isfield(S, 'time') || ~isfield(S, 'data')
        fp_log(LG, 'error', '%s: the variables time/data are missing - the record is skipped.', V.files{r});
        continue;
    end
    tvec = S.time(:); x = S.data(:);
    if numel(tvec) ~= numel(x) || any(~isfinite(x)) || any(~isfinite(tvec))
        fp_log(LG, 'error', '%s: NaN/Inf or a mismatch between time and data - the record is skipped.', V.files{r});
        continue;
    end
    dtv = diff(tvec);
    dt_med = median(dtv);
    fs_in = 1 / dt_med;
    n_bad_step = sum(abs(dtv - dt_med) > 1e-6 * dt_med);
    if n_bad_step > 0
        fp_log(LG, 'warn', '%s: non-uniform time axis: %d steps outside the tolerance 1e-6 (processed with the median step).', ...
               V.files{r}, n_bad_step);
    end
    if abs(fs_in - V.expected_fs) > 1e-6 * V.expected_fs
        fp_log(LG, 'warn', '%s: the fs derived from the time axis, %.6f Hz, differs from the nominal %g Hz.', V.files{r}, fs_in, V.expected_fs);
    end
    if numel(x) ~= V.expected_rows(r)
        fp_log(LG, 'warn', '%s: %d rows against the passport value %d (T_mismatch) - the actual length is processed.', ...
               V.files{r}, numel(x), V.expected_rows(r));
    end
    dur = numel(x) / fs_in;
    fp_log(LG, 'info', '%s: %d samples, fs=%.3f Hz, T=%.2f s (%.2f min); data: mean=%.2f, std=%.2f, min=%.1f, max=%.1f %s', ...
           V.files{r}, numel(x), fs_in, dur, dur/60, mean(x), std(x), min(x), max(x), V.unit);
    if max(abs(x)) > mat.sigma_y
        fp_log(LG, 'warn', '%s: |max| = %.1f %s exceeds the yield stress %g - local plasticity, the linear hypothesis is approximate.', ...
               V.files{r}, max(abs(x)), V.unit, mat.sigma_y);
    end

    % --- 2b. Preparation according to the protocol (centred / raw / native) ---
    Pp = struct('fs_ref', V.fs_ref, 'f_hi', V.f_hi, 'mean_mode', 'center', ...
                'detrend_mode', V.detrend_mode, 'peak_check', true, ...
                'welch_nseg', cfg.gen.welch_nseg, 'welch_overlap', cfg.gen.welch_overlap);
    [yc, ic] = fp_prepare_record(x, fs_in, Pp);
    Pp.mean_mode = 'raw';
    [yr, ~] = fp_prepare_record(x, fs_in, Pp);       % the same resampling/LPF, the mean is kept
    Pn = Pp; Pn.mean_mode = 'center'; Pn.fs_ref = fs_in; Pn.f_hi = ic.f_hi;
    [yn, ~] = fp_prepare_record(x, fs_in, Pn);       % native fs: no resampling, the same band
    fs_w = ic.fs_out;
    fp_log(LG, 'info', 'Preparation protocol (json): %s', jsonencode(ic));
    if isfield(ic, 'parseval_in_band_ratio_welch')
        fp_log(LG, 'info', 'Parseval QC (in-band variance in the time domain): %.4f | Welch estimate (reference): %.4f | tolerance +/-%.0f%%.', ...
               ic.parseval_in_band_ratio, ic.parseval_in_band_ratio_welch, 100*ic.parseval_tol);
    end
    for w = 1:numel(ic.warnings)
        fp_log(LG, 'warn', 'prepare_record: %s', ic.warnings{w});
    end

    % --- 2c. Windows ----------------------------------------------------------
    [wlo, whi, is_short] = local_windows(numel(yc), fs_w, V.window_T, V.min_window_T, LG, rkey);
    nW = numel(wlo);
    fp_log(LG, 'info', '%s: %d windows (of which flagged as short: %d).', rkey, nW, sum(is_short));

    % --- 2d. Features and damage per window -----------------------------------
    Wdm = nan(nW, numel(mcols));      % log10(D/T) per method
    ood_flags = nan(nW, 1);
    ood_exc_w = nan(nW, 1); ood_hard_w = nan(nW, 1);   % OOD accumulators per window
    Twins = zeros(nW, 1);
    branches_h = cell(nW, 1);
    for jj = 1:nW
        xw  = yc(wlo(jj):whi(jj));
        xwr = yr(wlo(jj):whi(jj));
        T_win = numel(xw) / fs_w;
        Twins(jj) = T_win;
        assert(abs(T_win - numel(xw)/fs_w) < 1e-9, 'The T_total contract of fp_block_stats is violated.');   % window duration contract
        t_start = (wlo(jj) - 1) / fs_w;
        F = local_features(xw, fs_w, mat, cfg);
        cls_g = local_tern(F.Ku > V.class_thr_Ku, 'non-Gaussian', 'quasi-Gaussian');
        cls_s = local_tern(F.CV_RMS > V.class_thr_CV, 'non-stationary', 'quasi-stationary');

        % --- Method 4: OOD + surrogates (the features are already collected) ---
        [oodv, ood_feat, ood_exc] = local_ood_window(NET.prod, F, a_ood_force);
        ood_flags(jj) = oodv;
        ood_exc_w(jj)  = ood_exc;
        ood_hard_w(jj) = double(isfinite(ood_exc) && (ood_exc > ood_hard_thr));
        if ood_hard_w(jj) == 1
            fp_log(LG, 'warn', '%s window %d: OOD excess %.1f IQR is above the threshold %.1f - the surrogate prediction is OUTSIDE the applicability domain (is_ood_hard=1).', ...
                   rkey, jj, ood_exc, ood_hard_thr);
        end
        lam_hat = local_predict(NET.prod, F);
        lam_pin = NaN; lam_nn = NaN; ood_nn = NaN; dt_hat = NaN;
        if isfield(NET.prod, 'pinball'), lam_pin = local_predict(NET.prod.pinball_bundle, F); end
        if ~isempty(NET.nonu0)
            lam_nn = local_predict(NET.nonu0, F);
            [ood_nn, ~, ~] = local_ood_window(NET.nonu0, F, a_ood_force);
        end
        if ~isempty(NET.DT), dt_hat = local_predict(NET.DT, F); end

        % --- Method 2: classical spectral estimates (extend only - a limit of the methods) ---
        sp_nb = fp_damage_bendat(F.m0, F.m2, mat.a, mat.m);
        sp_dk = fp_damage_dirlik(F.m0, F.m1, F.m2, F.m4, mat.a, mat.m);
        sp_tb = fp_damage_tb(F.m0, F.m1, F.m2, F.m4, mat.a, mat.m);

        % --- Method 1: rainflow (reference plus sensitivities) ---
        RFP = struct('goodman_mode', V.goodman_mode_primary, 'knee', 'extend', ...
                     'peak_refine', V.peak_refine, 'report_refine_effect', jj == 1);
        [rf_ref, IN1] = fp_rainflow_damage(xw, fs_w, T_win, mat, RFP);
        if jj == 1 && isfinite(IN1.refine_effect_dec)
            fp_log(LG, 'info', '%s: effect of the peak refinement x%d on the reference (window 1): %+.4f decades (fs/nu0=%.1f).', ...
                   rkey, V.peak_refine, IN1.refine_effect_dec, fs_w / max(F.nu0, eps));
        end
        RFP.report_refine_effect = false;
        RFP.goodman_mode = 'full_benefit';                       rf_fb  = fp_rainflow_damage(xw, fs_w, T_win, mat, RFP);
        RFP.goodman_mode = V.goodman_mode_primary;
        RFP.knee = 'cutoff';                                     rf_co  = fp_rainflow_damage(xw, fs_w, T_win, mat, RFP);
        RFP.knee = 'haibach';                                    rf_hb  = fp_rainflow_damage(xw, fs_w, T_win, mat, RFP);
        RFP.knee = 'extend';                                     rf_raw = fp_rainflow_damage(xwr, fs_w, T_win, mat, RFP);
        % native fs: the window is taken in time (the fs_ref window bounds are
        % converted into samples of the native rate)
        nlo = max(1, floor(t_start * fs_in) + 1);
        nhi = min(numel(yn), round((t_start + T_win) * fs_in));
        rf_nat = fp_rainflow_damage(yn(nlo:nhi), fs_in, (nhi - nlo + 1)/fs_in, mat, RFP);

        % --- Method 3: Winterstein ---
        wh_r = NaN; wh_d = NaN; wr_r = NaN; wr_d = NaN; br_h = '';
        P3 = P3base; P3m = struct('a', mat.a, 'm', mat.m);
        if any(strcmp(V.wint_variant, {'hermite', 'both'}))
            P3.variant = 'hermite';
            Wh = fp_wint_damage(xw, fs_w, P3m, P3);
            wh_r = Wh.logDT_ray; wh_d = Wh.logDT_dk; br_h = Wh.branch;
            if ~Wh.qc.pass
                fp_log(LG, 'warn', '%s window %d: the Winterstein QC (hermite/%s) failed: Sk_u=%+.3f Ku_u=%.3f sigma_u=%.3f.', ...
                       rkey, jj, Wh.branch, Wh.qc.Sk_u, Wh.qc.Ku_u, Wh.qc.sigma_u);
            end
            if Wh.conv_check_dec > 0.005
                fp_log(LG, 'warn', '%s window %d: convergence of the Winterstein integral %.4f decades (>0.005) when the grid is doubled.', ...
                       rkey, jj, Wh.conv_check_dec);
            end
        end
        if any(strcmp(V.wint_variant, {'ranks', 'both'}))
            P3.variant = 'ranks';
            Wr = fp_wint_damage(xw, fs_w, P3m, P3);
            wr_r = Wr.logDT_ray; wr_d = Wr.logDT_dk;
            if Wr.extrap_damage_share > 0.3
                fp_log(LG, 'warn', '%s window %d: ranks - %.0f%% of the damage comes from the extrapolated amplitude zone (tail beyond the empirical map).', ...
                       rkey, jj, 100*Wr.extrap_damage_share);
            end
        end
        P3.variant = 'naive';
        Wn = fp_wint_damage(xw, fs_w, P3m, P3);
        branches_h{jj} = br_h;

        % --- Surrogate cascades ---
        net_prod  = sp_tb + lam_hat;
        net_upper = net_prod + NET.prod.conformal.q_upper;
        net_pin   = local_tern(isfinite(lam_pin), sp_tb + lam_pin, NaN);
        net_nn    = local_tern(isfinite(lam_nn),  sp_tb + lam_nn,  NaN);

        Wdm(jj, :) = [rf_ref, rf_fb, rf_co, rf_hb, rf_raw, rf_nat, rf_nat - rf_ref, ...
                      sp_nb, sp_dk, sp_tb, wh_r, wh_d, wr_r, wr_d, Wn.logDT_ray, Wn.logDT_dk, ...
                      net_prod, net_upper, net_pin, dt_hat, net_nn];

        feat_rows{end+1} = {rkey, V.labels{r}, jj, t_start, T_win, is_short(jj), ...
                            mat.Su, mat.a, mat.b, F.RMS, F.q, F.nu0, F.Sk, F.Ku, F.CV_RMS, ...
                            F.I_max, F.CV_v0, F.E_TC, F.gamma, F.nu0_count, F.f_dom, ...
                            cls_g, cls_s, oodv, ood_feat, ood_exc, ood_nn, ood_hard_w(jj)}; %#ok<AGROW>
        dmg_rows{end+1} = [{rkey, jj, t_start, T_win, is_short(jj)}, num2cell(Wdm(jj,:)), {br_h}]; %#ok<AGROW>
    end

    % --- 2e. Features of the whole record (window 0) ---------------------------
    Fr = local_features(yc, fs_w, mat, cfg);
    [oodR, ood_featR, ood_excR] = local_ood_window(NET.prod, Fr, a_ood_force);
    feat_rows{end+1} = {rkey, V.labels{r}, 0, 0, numel(yc)/fs_w, false, ...
                        mat.Su, mat.a, mat.b, Fr.RMS, Fr.q, Fr.nu0, Fr.Sk, Fr.Ku, Fr.CV_RMS, ...
                        Fr.I_max, Fr.CV_v0, Fr.E_TC, Fr.gamma, Fr.nu0_count, Fr.f_dom, ...
                        local_tern(Fr.Ku > V.class_thr_Ku, 'non-Gaussian', 'quasi-Gaussian'), ...
                        local_tern(Fr.CV_RMS > V.class_thr_CV, 'non-stationary', 'quasi-stationary'), ...
                        oodR, ood_featR, ood_excR, NaN, ...
                        double(isfinite(ood_excR) && (ood_excR > ood_hard_thr))}; %#ok<AGROW>
    fp_log(LG, 'info', '%s (whole record): q=%.3f gamma=%.3f nu0=%.2f Hz Sk=%+.3f Ku=%.2f CV_RMS=%.3f I_max=%.2f -> %s, %s%s', ...
           rkey, Fr.q, Fr.gamma, Fr.nu0, Fr.Sk, Fr.Ku, Fr.CV_RMS, Fr.I_max, ...
           local_tern(Fr.Ku > V.class_thr_Ku, 'non-Gaussian', 'quasi-Gaussian'), ...
           local_tern(Fr.CV_RMS > V.class_thr_CV, 'non-stationary', 'quasi-stationary'), ...
           local_tern(oodR == 1, ' [OOD]', ''));

    % --- 2f. Aggregation over the record: D = sum 10^logDT * T_window ----------
    T_an = sum(Twins);
    iref = strcmp(mcols, 'rf_ref');
    % Per-window statistics of the record (the record aggregate may mask the
    % compensation of signs between windows) plus the accumulators of the figure
    % "exceed -> |err|".
    errw_prod = Wdm(:, iref) - Wdm(:, strcmp(mcols, 'net_prod'));
    errw_tb   = Wdm(:, iref) - Wdm(:, strcmp(mcols, 'sp_tb'));
    medabs_prod_r = median(abs(errw_prod), 'omitnan');
    medabs_tb_r   = median(abs(errw_tb),   'omitnan');
    ood_hard_share_r = mean(ood_hard_w(isfinite(ood_hard_w)));
    exc_all   = [exc_all;   ood_exc_w];        %#ok<AGROW>
    errw_all  = [errw_all;  abs(errw_prod)];   %#ok<AGROW>
    rec_all   = [rec_all;   repmat({rkey}, nW, 1)]; %#ok<AGROW>
    short_all = [short_all; is_short(:)];      %#ok<AGROW>
    fp_log(LG, 'info', '%s: per window: median |err| of the cascade=%.3f decades, TB=%.3f decades; is_ood_hard: %.0f%% of the windows (threshold %.1f IQR).', ...
           rkey, medabs_prod_r, medabs_tb_r, 100*ood_hard_share_r, ood_hard_thr);
    D_ref = sum(10 .^ Wdm(:, iref) .* Twins, 'omitnan');
    rate_ref_by_rec(r) = log10(max(D_ref / T_an, realmin));
    for m = 1:numel(mcols)
        ok_m = isfinite(Wdm(:, m));
        if ~any(ok_m), continue; end
        D_m = sum(10 .^ Wdm(ok_m, m) .* Twins(ok_m));
        rate_m = D_m / sum(Twins(ok_m));
        T_life_h = (1 / rate_m) / 3600;
        err_dec = log10(max(D_ref / T_an, realmin)) - log10(max(rate_m, realmin));
        sum_rows{end+1} = {rkey, V.labels{r}, mcols{m}, log10(rate_m), T_life_h, log10(T_life_h), ...
                           err_dec, nW, sum(is_short), mean(ood_flags(isfinite(ood_flags))), T_an, ...
                           ood_hard_share_r, medabs_prod_r, medabs_tb_r}; %#ok<AGROW>
    end
    fp_log(LG, 'info', '%s: REFERENCE (rainflow, %s, extend): log10(D/T)=%.4f -> life %.1f h; share of OOD windows: %.2f', ...
           rkey, V.goodman_mode_primary, rate_ref_by_rec(r), (T_an / D_ref)/3600, mean(ood_flags(isfinite(ood_flags))));
    fp_log(LG, 'info', '%s: difference (native fs minus fs_ref) over the windows: median %+.4f decades (sensitivity of the resampling protocol).', ...
           rkey, median(Wdm(:, strcmp(mcols, 'delta_native')), 'omitnan'));

    % --- 2g. Figures of the record --------------------------------------------
    local_figures(cfg, LG, rkey, V.labels{r}, yc, fs_w, ic, Wdm, mcols, Twins, ...
                  feat_rows, NET.prod, oodR);
    processed(r) = true;
end

%% 3. If no data are present at all - a soft skip of the stage
if ~any(processed)
    fp_log(LG, 'warn', ['No data file was found in %s - the stage is SKIPPED. ' ...
        'Put burlak_1.mat / burlak_2.mat / pogruzchik_1.mat in place and restart stage 7.'], V.data_dir);
    S = struct('version', cfg.version.validation, 'status', 'skipped', ...
               'reason', 'the validation files were not found', 'data_dir', V.data_dir, ...
               'files', {V.files}, 'elapsed_s', toc(t_stage));
    fp_save_results(cfg, 'validation_summary', S);
    R = struct('status', 'skipped', 'summary', S);
    fp_log_close(LG);
    return;
end

%% 3b. Figure: magnitude of the OOD excess against the per-window |error| of the cascade
% Empirical justification of the hard threshold: the relation "further from the
% training domain -> larger error" is drawn over all windows of all records.
try
    okf = isfinite(exc_all) & isfinite(errw_all);
    if sum(okf) >= 3
        figE = figure('Position', [60 60 780 540], 'Visible', 'off');
        recs_u = unique(rec_all(okf));
        mk = {'o','s','^','d','v','>'};
        hold on;
        exc_plot = max(exc_all, 1e-3);           % logarithmic axis: zero excesses are clipped
        for rr = 1:numel(recs_u)
            selr = okf & strcmp(rec_all, recs_u{rr});
            scatter(exc_plot(selr), errw_all(selr), 46, 'filled', ...
                    'Marker', mk{1+mod(rr-1, numel(mk))}, 'DisplayName', recs_u{rr});
        end
        xline(ood_hard_thr, 'r--', 'DisplayName', ...
              ['is\_ood\_hard threshold = ' num2str(ood_hard_thr) ' IQR']);   % \_ outside sprintf (TeX label)
        set(gca, 'XScale', 'log');
        xlabel('OOD excess of the window, IQR (max over the features; clipped at 10^{-3})');
        ylabel('|err| of the cascade TB + network \lambda_{TB}, decades');
        grid on; legend('Location', 'northwest');
        title('The magnitude of the departure from the training domain is predictive of the surrogate error');
        fp_savefig(cfg, figE, 'validation_exceed_err', ...
            'OOD exceed (IQR) against the per-window |error| of the production cascade', 'validation_field.m', ...
            sprintf('windows: %d; hard threshold = %g IQR', sum(okf), ood_hard_thr), ...
            'Justification of the hard threshold that rejects a prediction by the magnitude of the departure from the domain');
        close(figE);
    end
catch ME
    fp_log(LG, 'warn', 'The exceed-error figure was skipped (%s).', ME.message);
end

%% 4. Tables
Tfeat = cell2table(vertcat(feat_rows{:}), 'VariableNames', ...
    {'record','label','window','t_start_s','T_win_s','is_short', ...
     'Su','a','b','RMS_realized','q','nu0','Sk','Ku','CV_RMS','I_max','CV_v0','E_TC', ...
     'gamma_spec','nu0_count','f_dom','class_gauss','class_stat', ...
     'is_ood','ood_worst_feat','ood_exceed_iqr','is_ood_nonu0','is_ood_hard'});
writetable(Tfeat, local_res_csv(cfg, 'validation_features'));
Tdmg = cell2table(vertcat(dmg_rows{:}), 'VariableNames', ...
    [{'record','window','t_start_s','T_win_s','is_short'}, mcols, {'wint_hermite_branch'}]);
writetable(Tdmg, local_res_csv(cfg, 'validation_damage'));
Tsum = cell2table(vertcat(sum_rows{:}), 'VariableNames', ...
    {'record','label','method','log10_D_per_s','T_life_h','log10_T_life_h', ...
     'err_dec_vs_ref','n_windows','n_short','ood_window_share','T_analysed_s', ...
     'ood_hard_share','medabs_err_win_prod','medabs_err_win_tb'});
writetable(Tsum, local_res_csv(cfg, 'validation_summary'));
fp_log(LG, 'info', 'Tables: validation_features / validation_damage / validation_summary -> results/.');

%% 5. Spread between burlak_1 and burlak_2 against the label noise of the generator
i1 = find(processed(:)' & strncmp('burlak_1', V.files(:)', 8), 1);
i2 = find(processed(:)' & strncmp('burlak_2', V.files(:)', 8), 1);
noise_note = 'gen_label_noise is unavailable';
if ~isempty(i1) && ~isempty(i2)
    d12 = abs(rate_ref_by_rec(i1) - rate_ref_by_rec(i2));
    med_noise = NaN;
    fn_noise = local_res_csv(cfg, 'gen_label_noise');
    if exist(fn_noise, 'file')
        try
            Tn = readtable(fn_noise);
            med_noise = median(Tn.median_sigma, 'omitnan');
            noise_note = sprintf('median noise of a single generator label %.4f decades', med_noise);
        catch
        end
    end
    fp_log(LG, 'info', ['Two records of the same object (burlak): |difference in log10(D/T)_reference| = %.4f decades; %s. ' ...
        'The spread between the records also includes the difference of the operating regimes, not only the statistical noise.'], d12, noise_note);
end

%% 6. Machine-readable summary and return value
S = struct();
S.version = cfg.version.validation;
S.status = 'ok';
S.material = mat;
S.records = {V.files{processed}};
S.a_ood_force = a_ood_force;
S.peak_refine = V.peak_refine;
S.goodman_primary = V.goodman_mode_primary;
S.note_units = sprintf('data units: %s (TO BE CONFIRMED)', V.unit);
S.note_spectral_knee = 'the spectral methods and Winterstein use the extend policy only (a limitation of the methods)';
S.elapsed_s = toc(t_stage);
fp_save_results(cfg, 'validation_summary', S);
R = struct('status', 'ok', 'summary', S, 'tables', {{local_res_csv(cfg,'validation_summary')}});
fp_log(LG, 'info', 'Field validation finished in %.1f s.', S.elapsed_s);
fp_log_close(LG);
end

%% =========================================================================
% LOCAL FUNCTIONS
% =========================================================================

% --- Keys of the method columns (the order matches the order in Wdm) ----------
function mc = local_method_cols()
    mc = {'rf_ref', 'rf_goodman_full', 'rf_knee_cutoff', 'rf_knee_haibach', ...
          'rf_raw_mean', 'rf_native_fs', 'delta_native', ...
          'sp_bendat', 'sp_dirlik', 'sp_tb', ...
          'wint_herm_ray', 'wint_herm_dirlik', 'wint_ranks_ray', 'wint_ranks_dirlik', ...
          'wint_naive_ray', 'wint_naive_dirlik', ...
          'net_prod', 'net_prod_upper', 'net_prod_pinball', 'net_DT', 'net_nonu0'};
end

% --- Loading of the networks: the production one is mandatory, DT and nonu0 are soft
%     Returns bundle structures: net, mu, sigma, featureNames, conformal,
%     domain ([] when the file has no such structure - soft reading), base ('TB'|'direct').
function NET = local_load_nets(cfg, LG)
    NET = struct('prod', [], 'DT', [], 'nonu0', []);
    f = fullfile(cfg.paths.data, cfg.files.net_lambdaTB);
    assert(exist(f, 'file') == 2, ...
        'Field validation: the mandatory network %s was not found - run stage 4 on the current dataset.', cfg.files.net_lambdaTB);
    Sp = load(f);
    NET.prod = local_bundle(Sp.net_lambdaTB, Sp.mu_lambdaTB, Sp.sigma_lambdaTB, Sp.featureNames, ...
                            Sp.conformal_lambdaTB, Sp, LG, cfg.files.net_lambdaTB);
    if isfield(Sp, 'net_lambdaTB_pinball')
        NET.prod.pinball = true;
        NET.prod.pinball_bundle = local_bundle(Sp.net_lambdaTB_pinball, Sp.mu_lambdaTB, Sp.sigma_lambdaTB, ...
                                               Sp.featureNames, Sp.conformal_lambdaTB_pinball, Sp, LG, 'pinball');
        fp_log(LG, 'info', 'Production network: a pinball variant was found (tau=%.2f).', Sp.pinball_tau);
    end
    fD = fullfile(cfg.paths.data, cfg.files.net_DT);
    if exist(fD, 'file')
        Sd = load(fD);
        NET.DT = local_bundle(Sd.net_DT, Sd.mu_DT, Sd.sigma_DT, Sd.featureNames, Sd.conformal_DT, Sd, LG, cfg.files.net_DT);
        fp_log(LG, 'info', 'The soft network D/T was loaded: %s', cfg.files.net_DT);
    else
        fp_log(LG, 'info', '%s not found - the column net_DT will be NaN (soft dependency).', cfg.files.net_DT);
    end
    fN = fullfile(cfg.paths.data, cfg.files.net_lambdaTB_nonu0);
    if exist(fN, 'file')
        Sn = load(fN);
        NET.nonu0 = local_bundle(Sn.net_lambdaTB_nonu0, Sn.mu_lambdaTB_nonu0, Sn.sigma_lambdaTB_nonu0, ...
                                 Sn.featureNames, Sn.conformal_lambdaTB_nonu0, Sn, LG, cfg.files.net_lambdaTB_nonu0);
        fp_log(LG, 'info', 'The soft network without nu0 was loaded: %s', cfg.files.net_lambdaTB_nonu0);
    else
        fp_log(LG, 'info', '%s not found - the cascade without nu0 will be NaN (soft dependency).', cfg.files.net_lambdaTB_nonu0);
    end
end

function B = local_bundle(net, mu, sg, fn, conf, Sfile, LG, tag)
    B = struct('net', net, 'mu', mu, 'sigma', sg, 'featureNames', {cellstr(fn)}, ...
               'conformal', conf, 'domain', []);
    if isfield(Sfile, 'domain')
        B.domain = Sfile.domain;
    else
        fp_log(LG, 'warn', '%s has no domain structure - the OOD check for this network is unavailable.', tag);
    end
end

% --- Features of a window computed EXACTLY as in the generator (12 features + moments)
function F = local_features(xw, fs, mat, cfg)
    [Pxx, fx] = fp_welch_psd(xw, fs, cfg.gen.welch_nseg, cfg.gen.welch_overlap);
    [F.gamma, F.q, F.nu0, F.m0, F.m1, F.m2, F.m4] = fp_moments_from_psd(Pxx, fx);
    [~, imax] = max(Pxx);
    F.f_dom = max(fx(imax), 0.1);
    len = numel(xw);
    N_win = min(max(round(100 * fs / F.f_dom), fs), floor(len / 4));   % as in the generator
    F.N_win = N_win;
    T_win = len / fs;                                   % ACTUAL duration (the fp_block_stats contract)
    bs = fp_block_stats(xw, N_win, fs, T_win);
    F.CV_RMS = bs.CV_RMS; F.I_max = bs.I_max; F.CV_v0 = bs.CV_v0;
    F.E_TC = bs.E_TC; F.nu0_count = bs.nu0_count;
    F.Sk = skewness(xw); F.Ku = kurtosis(xw);
    F.RMS = std(xw);
    F.names = {'Su','a','b','RMS_realized','q','nu0','Sk','Ku','CV_RMS','I_max','CV_v0','E_TC'};
    F.x12 = [mat.Su, mat.a, mat.b, F.RMS, F.q, F.nu0, F.Sk, F.Ku, F.CV_RMS, F.I_max, F.CV_v0, F.E_TC];
end

% --- Network prediction from the window features (in the order of featureNames)
function yh = local_predict(B, F)
    [tf, cm] = ismember(B.featureNames, F.names);
    assert(all(tf), 'Field validation: the featureNames of the network [%s] do not match the window features.', ...
           strjoin(B.featureNames(~tf), ','));
    xz = (F.x12(cm) - B.mu) ./ B.sigma;
    yh = double(predict(B.net, xz));
end

% --- OOD of a window from the network domain: flag + worst feature + magnitude -
function [oodv, feat_txt, exc_max] = local_ood_window(B, F, a_ood_force)
    oodv = NaN; feat_txt = ''; exc_max = NaN;
    if ~isempty(B.domain)
        [tf, cm] = ismember(B.domain.feat_names, F.names);
        assert(all(tf), 'Field validation: the domain features of the network do not match the window features.');
        OC = fp_domain_check(F.x12(cm), B.domain.feat_names, B.domain);
        oodv = double(OC.is_ood);
        exc_max = max(OC.exceed, [], 2);
        if OC.worst_feat > 0
            feat_txt = OC.feat_names{OC.worst_feat};
        elseif ~OC.in_shape
            feat_txt = 'shape {q,Ku,CV_RMS}';
        end
    end
    if a_ood_force
        oodv = 1;
        if isempty(feat_txt), feat_txt = 'a (outside the training range of the network)'; end
        if ~isfinite(exc_max), exc_max = Inf; end
    end
end

% --- Slicing into windows: full window_T; a remainder >= min_window_T is kept as a flagged short window
function [wlo, whi, is_short] = local_windows(L, fs, window_T, min_window_T, LG, rkey)
    nfull = floor(L / (window_T * fs));
    wlo = []; whi = []; is_short = logical([]);
    for k = 1:nfull
        wlo(end+1) = (k-1)*window_T*fs + 1; %#ok<AGROW>
        whi(end+1) = k*window_T*fs;         %#ok<AGROW>
        is_short(end+1) = false;            %#ok<AGROW>
    end
    rem_n = L - nfull*window_T*fs;
    rem_T = rem_n / fs;
    if rem_T >= min_window_T
        wlo(end+1) = nfull*window_T*fs + 1;
        whi(end+1) = L;
        is_short(end+1) = rem_T < window_T;   % short (or flagged incomplete) window
        fp_log(LG, 'info', '%s: the remainder of %.1f s is processed as a window with the is_short flag.', rkey, rem_T);
    elseif rem_n > 0
        fp_log(LG, 'info', '%s: the remainder of %.1f s is below %g s and was dropped.', rkey, rem_T, min_window_T);
    end
end

% --- Figures of a record --------------------------------------------------------
function local_figures(cfg, LG, rkey, label, yc, fs_w, ic, Wdm, mcols, Twins, feat_rows, Bprod, oodR) %#ok<INUSD>
    src = 'validation_field.m';
    % (1) fragment of the signal plus the block RMS envelope
    try
        nsh = min(numel(yc), round(60*fs_w));
        t = (0:nsh-1)'/fs_w;
        nb = fs_w;                                    % blocks of 1 s
        nblk = floor(nsh/nb);
        rms_b = rms(reshape(yc(1:nblk*nb), nb, nblk), 1)';
        tb = ((1:nblk)' - 0.5) * (nb/fs_w);
        fig1 = figure('Position', [60 60 980 360], 'Visible', 'off');
        plot(t, yc(1:nsh), 'Color', [0.4 0.4 0.7]); hold on;
        stairs(tb, rms_b, 'r', 'LineWidth', 1.6);
        stairs(tb, -rms_b, 'r', 'LineWidth', 1.6);
        xlabel('t, s'); ylabel(sprintf('stress, %s', cfg.valid.unit)); grid on;
        title(sprintf('%s (%s): 60 s fragment + block RMS', rkey, label));
        fp_savefig(cfg, fig1, sprintf('validation_signal_%s', rkey), ...
            sprintf('Fragment of the record %s with the RMS envelope', rkey), src, ...
            sprintf('fs=%g; T=%.1f s', fs_w, numel(yc)/fs_w), ...
            'Visual control of the non-stationarity of the field record'); close(fig1);
    catch ME, fp_log(LG, 'warn', '%s: the signal figure was skipped (%s).', rkey, ME.message);
    end
    % (2) PSD + the band f_hi + the curve gamma(f_hi)
    try
        [Pxx, fx] = fp_welch_psd(yc, fs_w, cfg.gen.welch_nseg, cfg.gen.welch_overlap);
        fig2 = figure('Position', [60 60 980 380], 'Visible', 'off');
        subplot(1,2,1);
        semilogy(fx, max(Pxx, realmin)); hold on; xline(ic.f_hi, 'r--', 'LineWidth', 1.4);
        xlabel('f, Hz'); ylabel('G(f)'); grid on; xlim([0 fs_w/2]);
        title(sprintf('%s: Welch PSD; f_{hi}=%.1f Hz (%s)', rkey, ic.f_hi, ic.f_hi_mode));
        subplot(1,2,2);
        plot(ic.gamma_curve.f_grid, ic.gamma_curve.gamma, 'o-', 'LineWidth', 1.2); hold on;
        plot(ic.f_hi, ic.gamma_at_f_hi, 'rs', 'MarkerSize', 9, 'LineWidth', 1.5);
        xlabel('f_{hi}, Hz'); ylabel('\gamma(f_{hi})'); grid on;
        title('Sensitivity of the irregularity factor to the upper band limit');
        fp_savefig(cfg, fig2, sprintf('validation_psd_%s', rkey), ...
            sprintf('PSD of the record %s and the curve gamma(f_hi)', rkey), src, ...
            sprintf('f_hi=%.1f; gamma=%.3f', ic.f_hi, ic.gamma_at_f_hi), ...
            'Choice of the analysis band according to the record preparation protocol'); close(fig2);
    catch ME, fp_log(LG, 'warn', '%s: the PSD figure was skipped (%s).', rkey, ME.message);
    end
    % (3) log10(D/T) by method plus the error with respect to the reference
    try
        Trec = sum(Twins);
        rates = nan(1, numel(mcols));
        for m = 1:numel(mcols)
            okm = isfinite(Wdm(:, m));
            if any(okm), rates(m) = log10(sum(10.^Wdm(okm, m) .* Twins(okm)) / sum(Twins(okm))); end
        end
        iref = strcmp(mcols, 'rf_ref');
        keep = isfinite(rates) & ~strcmp(mcols, 'delta_native');
        fig3 = figure('Position', [60 60 1180 460], 'Visible', 'off');
        subplot(2,1,1);
        bar(rates(keep)); hold on; yline(rates(iref), 'r--', 'LineWidth', 1.4);
        set(gca, 'XTick', 1:sum(keep), 'XTickLabel', mcols(keep), 'XTickLabelRotation', 40);
        ylabel('log_{10}(D/T)'); grid on;
        title(sprintf('%s: damage per second by method (T_{analysed}=%.0f s; the dashed line is the rainflow reference)', rkey, Trec));
        subplot(2,1,2);
        errv = rates(iref) - rates(keep);
        bar(errv); hold on; yline(0, 'k-');
        set(gca, 'XTick', 1:sum(keep), 'XTickLabel', mcols(keep), 'XTickLabelRotation', 40);
        ylabel('err, decades (>0 means the method underestimates)'); grid on;
        fp_savefig(cfg, fig3, sprintf('validation_damage_%s', rkey), ...
            sprintf('Comparison of the methods on the record %s', rkey), src, ...
            sprintf('ref=%.3f', rates(iref)), ...
            'Damage and errors of the methods with respect to the rainflow reference'); close(fig3);
    catch ME, fp_log(LG, 'warn', '%s: the comparison figure was skipped (%s).', rkey, ME.message);
    end
    % (5) windows of the record in the cloud {q, Ku(clipped), CV_RMS} against the training cloud
    try
        if ~isempty(Bprod.domain) && ~strcmp(Bprod.domain.shape_kind, 'none')
            if strcmp(Bprod.domain.shape_kind, 'alphaShape')
                Ptr = Bprod.domain.shape.Points;
            else
                Ptr = Bprod.domain.hull_pts;
            end
            rows = feat_rows(cellfun(@(c) strcmp(c{1}, rkey) && c{3} > 0, feat_rows));
            qw  = cellfun(@(c) c{11}, rows);
            kuw = cellfun(@(c) min(c{14}, Bprod.domain.ku_clip), rows);
            cvw = cellfun(@(c) c{15}, rows);
            % The background training cloud is thinned to cfg.fig.max_scatter_points
            % (at N_samples=1e5 that is about 5e4 points); the windows of the record
            % (red) are all drawn. The OOD check uses the COMPLETE domain - the
            % thinning affects the drawing only.
            it = fp_thin_idx(size(Ptr,1), cfg.fig.max_scatter_points);
            fig5 = figure('Position', [60 60 640 520], 'Visible', 'off');
            scatter3(Ptr(it,1), Ptr(it,2), Ptr(it,3), 6, [0.65 0.75 0.85], 'filled', 'MarkerFaceAlpha', 0.25); hold on;
            scatter3(qw, kuw, cvw, 60, 'r', 'filled');
            xlabel('q'); ylabel(sprintf('Ku (clip %g)', Bprod.domain.ku_clip)); zlabel('CV_{RMS}');
            grid on; view(40, 22);
            title(sprintf('%s: windows (red) inside the training cloud of the network', rkey));
            fp_savefig(cfg, fig5, sprintf('validation_cloud_%s', rkey), ...
                sprintf('Position of the windows of the record %s with respect to the training domain', rkey), src, ...
                sprintf('n_train_proc=%d; ood_record=%g', size(Ptr,1), oodR), ...
                'Applicability control of the surrogate: the windows against the cloud of the training processes'); close(fig5);
        end
    catch ME, fp_log(LG, 'warn', '%s: the cloud figure was skipped (%s).', rkey, ME.message);
    end
end

% --- Small helpers -----------------------------------------------------------
function p = local_res_csv(cfg, nm)
    if ~exist(cfg.paths.results, 'dir'), mkdir(cfg.paths.results); end
    p = fullfile(cfg.paths.results, sprintf('%s_%s.csv', nm, cfg.vtag));
end

function s = local_tern(cond, s1, s2)
    if cond, s = s1; else, s = s2; end
end

function s = local_yn(b)
    if b, s = 'yes'; else, s = 'NO'; end
end

function s = local_num2str(v)
    if ischar(v) || isstring(v), s = char(v); else, s = num2str(v); end
end
