function C = fp_conformal_offsets(resid_cal, alpha)
% FP_CONFORMAL_OFFSETS - split-conformal calibration of predictions from the
% residuals r = y - yhat of the calibration (validation) subset.
%   q_two_sided: |y - yhat| <= q with coverage >= 1-alpha (interval yhat +/- q);
%   q_upper:      y <= yhat + q_upper with coverage >= 1-alpha (one-sided UPPER
%                 bound - the conservative contour against underestimation of
%                 damage).
% Finite-sample correction: rank k = ceil((n+1)*(1-alpha)).
    r = resid_cal(:); r = r(isfinite(r)); n = numel(r);
    C = struct('alpha', alpha, 'n_cal', n, 'q_two_sided', NaN, 'q_upper', NaN);
    if n < 10, return; end
    k = min(ceil((n + 1) * (1 - alpha)), n);
    sa = sort(abs(r)); C.q_two_sided = sa(k);
    ss = sort(r);      C.q_upper     = ss(k);
end
