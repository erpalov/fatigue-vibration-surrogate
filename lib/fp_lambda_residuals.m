function [logLam, valid, logD] = fp_lambda_residuals(base, Target, RMS, nu0, gam, q, a, b)
% FP_LAMBDA_RESIDUALS - SINGLE implementation of the classical logD estimates
% (Bendat/Dirlik/Tovo-Benasciutti) and of the residuals lambda = Target - logD_base.
% Shared by the perceptron, the Bayesian optimisation and the method comparison:
% it guarantees that the formulae stay consistent across the stages.
% base: 'NB' | 'DK' | 'TB'. Invalid rows return NaN (mask valid).
    m = -1 ./ b;
    switch upper(base)
        case 'NB'
            valid = isfinite(m) & (b ~= 0) & (nu0 > 0) & (RMS > 0) & (a > 0) & isfinite(Target);
            logD = log10(nu0) + m .* log10(sqrt(2) .* RMS ./ a) + gammaln(1 + m/2) ./ log(10);
        case 'DK'
            valid = isfinite(m) & (b ~= 0) & (nu0 > 0) & (RMS > 0) & (a > 0) & (gam > 0) & isfinite(Target);
            [m0, m1, m2, m4] = fp_reconstruct_moments(RMS, nu0, gam, q);
            logD = fp_damage_dirlik(m0, m1, m2, m4, a, m);
        case 'TB'
            valid = isfinite(m) & (b ~= 0) & (nu0 > 0) & (RMS > 0) & (a > 0) & (gam > 0) & isfinite(Target);
            [m0, m1, m2, m4] = fp_reconstruct_moments(RMS, nu0, gam, q);
            logD = fp_damage_tb(m0, m1, m2, m4, a, m);
        otherwise
            error('fp_lambda_residuals: unknown baseline %s', base);
    end
    logLam = Target - logD;
    logLam(~valid) = NaN;
end
