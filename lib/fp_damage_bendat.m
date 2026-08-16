function logD = fp_damage_bendat(m0, m2, a, m)
% FP_DAMAGE_BENDAT - narrow-band Bendat baseline: Rayleigh amplitudes, rate
% nu0 = sqrt(m2/m0). D_NB/T = nu0*a^(-m)*(sqrt(2*m0))^m*Gamma(1+m/2).
% The logarithm is taken through gammaln (stable for large m).
    nu0 = sqrt(m2 ./ m0);
    logD = log10(nu0) + m.*log10(sqrt(2.*m0)./a) + gammaln(1 + m/2)./log(10);
end
