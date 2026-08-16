function Gx = fp_psd_bimodal(freq, fc1, sep, w1, kap_jit, w2rel)
% FP_PSD_BIMODAL - bimodal PSD "low-frequency dominant mode + high-frequency
% mode". Shared primitive of the probe (maps q_bi, achievability cloud) and of
% the generator (fp_psd_from_plan, family 2): the formula for the variance
% shares lives ONLY here, so the map and the inversion are consistent by
% construction.
%
% PHYSICAL BACKGROUND. Field records of ground vehicles (all-terrain vehicle,
% loader) consist of dominant low-frequency manoeuvring/road loads plus a weak
% high-frequency contribution of structural resonances. The Vanmarcke bandwidth
% q = sqrt(1 - m1^2/(m0*m2)) of a pair of modes with a variance share kappa in
% the upper mode grows for a LARGE separation and a SMALL kappa (q -> 0.9+ at
% f2/f1 ~ 30 and kappa ~ 0.1). Balanced narrow peaks of comparable amplitude
% would limit q to about 0.6-0.7; covering the field range q = 0.77-0.91
% requires exactly the "dominant plus weak mode" arrangement.
%
% PARAMETRISATION (deterministic core plus a soft jitter in the generator):
%   kappa(sep) = clip(0.5*(SEP_REF/max(sep,SEP_REF))^1.2, 0.04, 0.55) -
%   the variance share of the upper mode DECREASES with the separation, so
%   q(sep) grows monotonically; the 1-D/2-D probe maps measure the realised
%   q(sep), which keeps the inversion exact.
%   Each mode is normalised to unit variance and the two are mixed with the
%   shares (1-kappa)/kappa; the width of the upper mode is w2 = max(w1,
%   w2rel*fc2) - the high-frequency contribution is realistically wider (a
%   resonance cluster rather than a line).
%
% INPUT:
%   freq   - frequency vector (Hz), as in fp_synth_from_psd;
%   fc1    - centre of the low-frequency mode (Hz) on the REFERENCE axis (the
%            fscale factor is applied by the calling code through the frequency
%            axis, see fp_psd_from_plan);
%   sep    - separation of the modes, fc2 = fc1 + sep (Hz);
%   w1     - width of the low-frequency mode (Hz);
%   kap_jit- [optional, default 1.0] jitter multiplier of kappa (the generator
%            uses 0.85..1.15);
%   w2rel  - [optional, default 0.08] relative width of the high-frequency mode:
%            w2 = max(w1, w2rel*fc2).
%
% OUTPUT: Gx >= 0 of the same length as freq (an unnormalised shape; the
% normalisation to unit RMS is done by fp_synth_from_psd).
    if nargin < 5 || isempty(kap_jit), kap_jit = 1.0;  end
    if nargin < 6 || isempty(w2rel),   w2rel   = 0.08; end
    SEP_REF = 60;                                   % separation below which the modes are balanced
    fc2 = fc1 + sep;
    kappa = 0.5 * (SEP_REF / max(sep, SEP_REF))^1.2;
    kappa = min(max(kappa * kap_jit, 0.04), 0.55);
    w2 = max(w1, w2rel * fc2);
    G1 = exp(-((freq - fc1) / max(w1, 1e-6)).^2);
    G2 = exp(-((freq - fc2) / max(w2, 1e-6)).^2);
    % Normalisation of the modes to unit "mass" (variance) before mixing:
    df = 1; if numel(freq) > 1, df = freq(2) - freq(1); end
    s1 = max(sum(G1) * df, eps);  s2 = max(sum(G2) * df, eps);
    Gx = (1 - kappa) * (G1 / s1) + kappa * (G2 / s2);
    Gx = max(Gx, 0);
end
