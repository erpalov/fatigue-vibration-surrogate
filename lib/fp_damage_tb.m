function logD = fp_damage_tb(m0, m1, m2, m4, a, m)
% FP_DAMAGE_TB - Tovo-Benasciutti method (improved version, Benasciutti & Tovo
% 2005):
%   D_TB = (b + (1-b)*alpha2^(m-1))*D_NB, where b is the weighting coefficient.
% D_NB is the narrow-band Bendat baseline (built on nu0).
    al1 = m1 ./ sqrt(m0 .* m2);
    al2 = m2 ./ sqrt(m0 .* m4);
    num = (al1 - al2) .* (1.112.*(1 + al1.*al2 - (al1 + al2)).*exp(2.11.*al2) + (al1 - al2));
    bb  = num ./ (al2 - 1).^2;
    bb  = min(max(bb, 0), 1);
    logD_NB = fp_damage_bendat(m0, m2, a, m);
    rho = bb + (1 - bb) .* al2.^(m - 1);
    logD = log10(rho) + logD_NB;
end
