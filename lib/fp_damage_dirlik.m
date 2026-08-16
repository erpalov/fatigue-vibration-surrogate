function logD = fp_damage_dirlik(m0, m1, m2, m4, a, m)
% FP_DAMAGE_DIRLIK - Dirlik method. Peak rate nu_p = sqrt(m4/m2). Closed-form
% amplitude moment:
%   M_m = D1*Q^m*Gamma(m+1) + (D2*R^m + D3)*2^(m/2)*Gamma(1+m/2).
% The narrow-band limit of the Dirlik PDF is Rayleigh(1) in AMPLITUDE (no
% division by 2^m). Guard: for degenerate coefficients (gamma -> 1) the
% Rayleigh(1) limit is used.
    nu_p = sqrt(m4 ./ m2);
    g2 = m2 ./ sqrt(m0 .* m4);                  % alpha2 (irregularity)
    xm = (m1 ./ m0) .* sqrt(m2 ./ m4);
    D1 = 2.*(xm - g2.^2) ./ (1 + g2.^2);
    R  = (g2 - xm - D1.^2) ./ (1 - g2 - D1 + D1.^2);
    D2 = (1 - g2 - D1 + D1.^2) ./ (1 - R);
    D3 = 1 - D1 - D2;
    Q  = 1.25.*(g2 - D3 - D2.*R) ./ D1;
    Mm = D1 .* Q.^m .* gamma(m+1) + (D2 .* R.^m + D3) .* 2.^(m/2) .* gamma(1 + m/2);
    bad = ~isfinite(Mm) | (R<=0) | (R>=1) | (Q<=0) | (D1<=0) | (Mm<=0);
    Mm(bad) = 2.^(m(bad)/2) .* gamma(1 + m(bad)/2);
    % E[S_a^m] = m0^(m/2)*M_m  (Z is the normalised AMPLITUDE)
    logD = log10(nu_p) - m.*log10(a) + (m/2).*log10(m0) + log10(Mm);
end
