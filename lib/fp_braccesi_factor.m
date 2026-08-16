function lam = fp_braccesi_factor(Sk, Ku, m)
% FP_BRACCESI_FACTOR - empirical non-Gaussianity correction factor of
% Braccesi et al. (2009) for spectral damage estimates.
%
%   lambda_nG = exp( (m^(3/2)/pi) * ( (Ku - 3)/5 - Sk^2/4 ) ),
%   D_nG = lambda_nG * D_Gauss  (in decades: log10 D_nG = log10 D_G + log10 lambda_nG).
%
% Source: Braccesi C., Cianetti F., Lori G., Pioli D. The frequency domain
% approach in virtual fatigue estimation of non-linear systems: the problem of
% non-Gaussian states of stress. Int. J. Fatigue 31 (2009) 766-775. The factor
% in this form is reproduced in review papers (e.g. J. Braz. Soc. Mech. Sci.
% Eng. 43:77, 2021, eq. (5)) and is applied together with the Tovo-Benasciutti
% and Dirlik methods (Pham 2019; Bohm, Kowalski 2020). The empirical fit is
% calibrated for softening processes of moderate non-Gaussianity; at large Ku
% and |Sk| it extrapolates, so the factor is clipped (see below) and is meant
% as a BASELINE of the main comparison table, not as a production method.
%
% INPUT:  Sk, Ku - skewness/kurtosis of the process (vectorised, equal size);
%         m - S-N slope exponent (scalar or the same size; m = -1/b > 0).
% OUTPUT: lam - damage multiplier (>0), clipped to [1e-4, 1e4] (|log10| <= 4
%         decades) against numerical blow-up of the extrapolation at the edges
%         of the dataset.
    arg = (m .^ 1.5 / pi) .* ((Ku - 3) / 5 - (Sk .^ 2) / 4);
    lam = exp(arg);
    lam = min(max(lam, 1e-4), 1e4);
end
