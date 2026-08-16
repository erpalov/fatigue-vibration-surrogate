function [logDT, INFO] = fp_rainflow_damage(x, fs, T, mat, P)
% FP_RAINFLOW_DAMAGE - reference rainflow damage per second for a signal in
% PHYSICAL units (MPa) [method 1]. Shared primitive of the field validation
% stage.
%
% INPUT:
%   x   - stress signal, MPa (centred or with its mean, according to the
%         protocol of the calling code); fs - Hz; T - actual duration, s;
%   mat - material: .a, .b (Basquin N=(S/a)^(1/b)), .Su, .N_base
%         (knee: sigma_knee = a*N_base^b);
%   P   - policies:
%     .goodman_mode - 'none' | 'no_benefit' | 'full_benefit'
%         (the conventions are IDENTICAL to fp_goodman_damage: no_benefit uses
%          denom = max(min(1-Sm/Su, 1), 1e-3), i.e. a compressive mean does NOT
%          reduce the equivalent amplitude; full_benefit uses
%          denom = max(1-Sm/Su, 1e-3));
%     .knee - policy below the S-N knee (S_eq < sigma_knee):
%         'extend'  - continuation of the Basquin branch (AS IN TRAINING: the
%                     dataset label was computed without an endurance limit);
%         'cutoff'  - endurance limit: the contribution of the cycle is 0;
%         'haibach' - Haibach knee: below the knee the slope is m' = 2m-1,
%                     N = N_base*(S_eq/sigma_knee)^(-(2m-1));
%     .peak_refine - integer k>=1: band-limited refinement of the peaks
%         interpft(x, k*N) BEFORE rainflow. Justification (verified
%         numerically): at fs/nu0 of about 13 samples per cycle the clipping of
%         the peaks by the sampling underestimates damage by up to about 0.04
%         decades at m=9; interpft (sinc interpolation) removes the artefact.
%         interpft assumes periodicity - the about 2 edge cycles out of
%         thousands give a negligible contribution;
%     .report_refine_effect - true: additionally compute the UNREFINED variant
%         and return INFO.refine_effect_dec (twice as expensive).
%
% OUTPUT: logDT = log10(D/T); INFO: .n_cycles (sum of Count), .n_rows,
%   .share_compr_mean (share of cycles with a compressive mean, weighted by
%   Count), .share_damage_below_knee (share of damage coming from cycles with
%   S_eq < sigma_knee - informative for the choice of the knee policy),
%   .sigma_knee, .n_invalid, .refine_effect_dec (NaN when not requested),
%   .logDT_unrefined.
    x = x(:);
    assert(all(isfinite(x)), 'fp_rainflow_damage: NaN/Inf in the input signal.');
    if ~isfield(P, 'peak_refine') || isempty(P.peak_refine), P.peak_refine = 1; end
    if ~isfield(P, 'report_refine_effect'), P.report_refine_effect = false; end
    k = max(round(P.peak_refine), 1);

    m = -1 / mat.b;
    sigma_knee = mat.a * mat.N_base ^ mat.b;
    INFO = struct('n_cycles', 0, 'n_rows', 0, 'share_compr_mean', NaN, ...
                  'share_damage_below_knee', NaN, 'sigma_knee', sigma_knee, ...
                  'n_invalid', 0, 'refine_effect_dec', NaN, 'logDT_unrefined', NaN, ...
                  'peak_refine', k, 'goodman_mode', P.goodman_mode, 'knee', P.knee);

    if k > 1
        y = interpft(x, k * numel(x));
    else
        y = x;
    end
    [logDT, INFO] = local_damage_from_signal(y, T, mat, m, sigma_knee, P, INFO);

    if P.report_refine_effect && k > 1
        INFO2 = INFO;
        [logDT_raw, ~] = local_damage_from_signal(x, T, mat, m, sigma_knee, P, INFO2);
        INFO.logDT_unrefined = logDT_raw;
        INFO.refine_effect_dec = logDT - logDT_raw;
    end
end

% --- rainflow -> Goodman -> knee -> Miner --------------------------------------
function [logDT, INFO] = local_damage_from_signal(y, T, mat, m, sigma_knee, P, INFO)
    rf = rainflow(y);                    % [Count, Range, Mean, iStart, iEnd]
    Count = rf(:,1); Range = rf(:,2); Mean = rf(:,3);
    S_a = Range / 2; S_m = Mean;
    switch P.goodman_mode
        case 'none'
            S_eq = S_a;
        case 'no_benefit'                % as in fp_goodman_damage: compression does not help
            denom = max(min(1 - S_m / mat.Su, 1), 1e-3);
            S_eq = S_a ./ denom;
        case 'full_benefit'
            denom = max(1 - S_m / mat.Su, 1e-3);
            S_eq = S_a ./ denom;
        otherwise
            error('fp_rainflow_damage: unknown goodman_mode "%s".', P.goodman_mode);
    end
    ok = isfinite(S_eq) & (S_eq > 0) & isfinite(Count);
    INFO.n_invalid = sum(~ok);
    Count = Count(ok); S_eq = S_eq(ok); S_m = S_m(ok);
    INFO.n_rows = numel(Count);
    INFO.n_cycles = sum(Count);
    if INFO.n_cycles > 0
        INFO.share_compr_mean = sum(Count(S_m < 0)) / INFO.n_cycles;
    end

    N = (S_eq / mat.a) .^ (1 / mat.b);   % Basquin branch ('extend' by default)
    below = S_eq < sigma_knee;
    switch P.knee
        case 'extend'
            dmg = Count ./ N;
        case 'cutoff'
            dmg = Count ./ N;
            dmg(below) = 0;
        case 'haibach'
            dmg = Count ./ N;
            m2 = 2*m - 1;
            Nh = mat.N_base .* (S_eq(below) / sigma_knee) .^ (-m2);
            dmg(below) = Count(below) ./ Nh;
        otherwise
            error('fp_rainflow_damage: unknown knee policy "%s".', P.knee);
    end
    D = sum(dmg);
    dmg_ext = Count ./ N;                % share of damage below the knee (on the 'extend' basis)
    if sum(dmg_ext) > 0
        INFO.share_damage_below_knee = sum(dmg_ext(below)) / sum(dmg_ext);
    end
    logDT = log10(max(D, realmin) / T);
end
