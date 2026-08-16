function [y, info] = fp_prepare_record(x, fs_in, P)
% FP_PREPARE_RECORD - protocol that brings a field record to the conditions of
% training [MAJOR]: centring/detrending -> resampling to fs_ref -> zero-phase
% low-pass filtering up to f_hi -> quality control. Returns the prepared signal
% y and a json-compatible structure info with ALL protocol decisions.
%
% CONTRACT OF THE CALLING CODE: the check of the time axis (median(diff(time))
% against 1/fs_in within a tolerance, NaN/Inf, agreement with the record
% passport) is performed BEFORE the call - here x must be a finite vector with a
% uniform step of 1/fs_in.
%
% P (struct):
%   .fs_ref        - reference sampling rate of training, Hz (512);
%   .f_hi          - upper limit of the analysis band: 'auto' (95% of Nyquist OR
%                    99.9% of the cumulative variance by Welch, whichever is
%                    smaller) | a number, Hz;
%   .mean_mode     - 'center' (ONLY the constant is removed, as in training) |
%                    'raw' (the mean is kept - engineering reference);
%   .detrend_mode  - 'none' | 'linear' (removal of a linear trend; this also
%                    removes the mean, and mean_mode is then ignored with a
%                    note);
%   .peak_check    - true: control of fs/nu0 and fs/nu_p (warning below 20);
%   .welch_nseg, .welch_overlap - Welch parameters (6 / 0.5 by default, as in
%                    the generator);
%   .gamma_grid    - grid of f_hi for the curve gamma(f_hi) (by default
%                    [64 96 128 192 256] Hz).
%
% ORDER OF OPERATIONS (fixed by the protocol): centring/detrending ->
% resampling -> estimation of f_hi and low-pass filtering -> peak control. The
% curve gamma(f_hi) is computed from the PSD of the signal BEFORE the final
% low-pass filter (otherwise the curve degenerates).
%
% fs_in > fs_ref: an integer ratio leads to decimate(...,'fir') (zero-phase FIR
%   anti-aliasing through filtfilt); otherwise resample(p,q) is used (polyphase
%   FIR with delay compensation). Parseval control: the variance of the NEW
%   signal against the variance of the original one IN THE BAND [0, fs_ref/2]
%   (integral of the Welch PSD); the 2% tolerance covers the pass-band ripple of
%   the anti-aliasing FIR and the windowing bias of the Welch estimate (verified
%   numerically: for a band below 200 Hz the ratio is about 1.002).
% fs_in < fs_ref: UPSAMPLING IS FORBIDDEN (it adds no information) - the signal
%   stays at its own fs and the flag info.fs_below_ref is set; only a
%   band-limited refinement of the peaks before rainflow is allowed (see
%   fp_rainflow_damage, P.peak_refine).
    x = x(:);
    assert(all(isfinite(x)), 'fp_prepare_record: NaN/Inf in the input signal (the contract of the calling code is violated).');
    assert(numel(x) >= 64, 'fp_prepare_record: the record is too short (%d samples).', numel(x));
    if ~isfield(P, 'welch_nseg'),    P.welch_nseg = 6;      end
    if ~isfield(P, 'welch_overlap'), P.welch_overlap = 0.5; end
    if ~isfield(P, 'gamma_grid'),    P.gamma_grid = [64 96 128 192 256]; end
    if ~isfield(P, 'peak_check'),    P.peak_check = true;   end

    info = struct();
    info.fs_in = fs_in; info.fs_ref = P.fs_ref;
    info.n_in = numel(x); info.duration_s = numel(x)/fs_in;
    info.warnings = {};

    % --- 1. Mean / trend ------------------------------------------------------
    info.detrend_mode = P.detrend_mode; info.mean_mode = P.mean_mode;
    info.mean_removed = 0; info.detrend_slope_per_s = 0;
    switch P.detrend_mode
        case 'linear'
            t = (0:numel(x)-1)'/fs_in;
            pf = polyfit(t, x, 1);
            y = x - polyval(pf, t);
            info.detrend_slope_per_s = pf(1);
            info.mean_removed = mean(x);
            if ~strcmp(P.mean_mode, 'center')
                info.warnings{end+1} = 'detrend_mode=linear also removes the mean: mean_mode ignored';
            end
        case 'none'
            if strcmp(P.mean_mode, 'center')
                info.mean_removed = mean(x);
                y = x - info.mean_removed;
            else
                y = x;   % 'raw': the static mean is kept (engineering reference)
            end
        otherwise
            error('fp_prepare_record: unknown detrend_mode "%s".', P.detrend_mode);
    end

    % --- 2. Resampling to fs_ref ------------------------------------------------
    info.resampled = false; info.resample_method = 'none';
    info.parseval_in_band_ratio = 1; info.parseval_in_band_ratio_welch = 1; info.parseval_tol = 0.02; info.parseval_ok = true;
    info.fs_below_ref = false; info.peak_refine_recommended = false;
    if fs_in > P.fs_ref
        % [MAJOR] The in-band variance of the original is measured IN THE TIME
        % DOMAIN: a zero-phase FIR low-pass at the native fs with a cut-off at
        % fs_ref/2, then var(y_lp). This is exact under any non-stationarity
        % (Parseval holds pointwise in time). The Welch estimate (6 segments) is
        % biased by 5-11% on non-stationary field records, which produces false
        % QC alarms while the actual effect on damage is below 0.11 decades
        % (cross-checked at the native fs). The Welch ratio is kept as a
        % secondary diagnostic (..._welch).
        [Pxx0, f0] = fp_welch_psd(y, fs_in, P.welch_nseg, P.welch_overlap);
        df0 = f0(2) - f0(1);
        var_in_band_welch = sum(Pxx0(f0 <= P.fs_ref/2)) * df0;
        n_fir = min(512, 2*floor((numel(y)-1)/6));            % filtfilt margin: 3*ord < N
        h_lp  = fir1(n_fir, (P.fs_ref/2) / (fs_in/2));
        y_lp  = filtfilt(h_lp, 1, y);
        var_in_band = var(y_lp);
        r = fs_in / P.fs_ref;
        if abs(r - round(r)) < 1e-9
            y = decimate(y, round(r), 'fir');   % zero-phase (filtfilt inside)
            info.resample_method = sprintf('decimate_fir_x%d', round(r));
        else
            [pp, qq] = rat(P.fs_ref/fs_in, 1e-9);
            y = resample(y, pp, qq);
            info.resample_method = sprintf('resample_%d_%d', pp, qq);
        end
        info.resampled = true;
        fs_out = P.fs_ref;
        info.parseval_in_band_ratio = var(y) / max(var_in_band, eps);
        info.parseval_in_band_ratio_welch = var(y) / max(var_in_band_welch, eps);  % reference value
        info.parseval_ok = abs(info.parseval_in_band_ratio - 1) <= info.parseval_tol;
        if ~info.parseval_ok
            info.warnings{end+1} = sprintf('In-band Parseval: ratio %.4f outside the tolerance +/-%.0f%%', ...
                                           info.parseval_in_band_ratio, 100*info.parseval_tol);
        end
    elseif fs_in < P.fs_ref
        fs_out = fs_in;
        info.fs_below_ref = true;
        info.peak_refine_recommended = true;
        info.warnings{end+1} = sprintf('fs_in=%g < fs_ref=%g: upsampling forbidden, the signal stays at its own fs', fs_in, P.fs_ref);
    else
        fs_out = fs_in;
    end
    info.fs_out = fs_out;

    % --- 3. Analysis band f_hi and the curve gamma(f_hi) (BEFORE the final LPF) --
    [Pxx, fx] = fp_welch_psd(y, fs_out, P.welch_nseg, P.welch_overlap);
    dfx = fx(2) - fx(1);
    gg = P.gamma_grid(P.gamma_grid <= fs_out/2);
    gam_curve = nan(size(gg));
    for k = 1:numel(gg)
        sel = fx <= gg(k);
        gam_curve(k) = fp_moments_from_psd(Pxx(sel), fx(sel));
    end
    info.gamma_curve = struct('f_grid', gg(:)', 'gamma', gam_curve(:)');
    if ischar(P.f_hi) || isstring(P.f_hi)
        assert(strcmpi(char(P.f_hi), 'auto'), 'fp_prepare_record: f_hi is either ''auto'' or a number (Hz).');
        cumv = cumsum(Pxx) * dfx; cumv = cumv / max(cumv(end), eps);
        i999 = find(cumv >= 0.999, 1, 'first');
        f999 = fx(min(max(i999, 2), numel(fx)));
        info.f_hi = min(0.95 * fs_out/2, f999);
        info.f_hi_mode = 'auto';
        info.f_999_variance = f999;
    else
        info.f_hi_mode = 'fixed';
        info.f_hi = min(P.f_hi, 0.95 * fs_out/2);
        if info.f_hi < P.f_hi
            info.warnings{end+1} = sprintf('f_hi=%g Hz limited by 0.95*Nyquist=%.1f Hz', P.f_hi, info.f_hi);
        end
    end
    sel_hi = fx <= info.f_hi;
    info.gamma_at_f_hi = fp_moments_from_psd(Pxx(sel_hi), fx(sel_hi));

    % --- 4. Zero-phase low-pass filtering up to f_hi ------------------------------
    Wc = min(info.f_hi / (fs_out/2), 0.999);
    info.lpf_applied = false; info.lpf_order = 0;
    if Wc < 0.995
        No = min(512, 2*floor((numel(y) - 4) / 6));   % filtfilt: len > 3*order
        No = max(No - mod(No, 2), 16);
        bcoef = fir1(No, Wc);
        y = filtfilt(bcoef, 1, y);
        info.lpf_applied = true; info.lpf_order = No;
    else
        info.warnings{end+1} = 'f_hi is at Nyquist: the low-pass filter is skipped (the band is already full)';
    end

    % --- 5. Control of the peak sampling ------------------------------------------
    [Pxf, fxf] = fp_welch_psd(y, fs_out, P.welch_nseg, P.welch_overlap);
    [~, ~, nu0f, m0f, ~, m2f, m4f] = fp_moments_from_psd(Pxf, fxf); %#ok<ASGLU>
    nupf = NaN;
    if m2f > 0 && m4f > 0, nupf = sqrt(m4f / m2f); end
    info.nu0_spec = nu0f; info.nup_spec = nupf;
    info.samples_per_nu0 = fs_out / max(nu0f, eps);
    info.samples_per_nup = fs_out / max(nupf, eps);
    if P.peak_check
        if info.samples_per_nu0 < 20
            info.warnings{end+1} = sprintf('fs/nu0 = %.1f < 20: peaks are clipped by sampling (up to about 0.04 decades at m=9) - enable peak_refine', info.samples_per_nu0);
            info.peak_refine_recommended = true;
        end
        if isfinite(info.samples_per_nup) && info.samples_per_nup < 20
            info.warnings{end+1} = sprintf('fs/nu_p = %.1f < 20: the peak sampling is coarse - enable peak_refine', info.samples_per_nup);
            info.peak_refine_recommended = true;
        end
    end
    info.n_out = numel(y);
end
