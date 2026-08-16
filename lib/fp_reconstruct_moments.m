function [m0, m1, m2, m4] = fp_reconstruct_moments(RMS, nu0, gam, q)
% FP_RECONSTRUCT_MOMENTS - reconstruction of the four spectral moments of the
% actual stress from the stored dataset columns (RMS_realized, nu0, gamma_spec,
% q). Verified: the round trip is an algebraic identity (to machine precision).
    m0 = RMS.^2;
    m2 = nu0.^2 .* m0;
    m4 = nu0.^4 .* m0 ./ gam.^2;               % from gamma = m2/sqrt(m0*m4)
    m1 = sqrt(max(1 - q.^2, 0)) .* nu0 .* m0;  % from q = sqrt(1-alpha1^2)
end
