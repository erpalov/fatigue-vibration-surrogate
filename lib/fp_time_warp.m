function [xw, W] = fp_time_warp(x, rate, oversample)
% FP_TIME_WARP - frequency modulation of a signal by a monotone warp of the time
% axis. Primitive of the generator.
%
% PHYSICAL BACKGROUND. A variable driving speed of the vehicle scales the
% instantaneous frequency of the road/manoeuvring excitation:
% x_fm(t) = x(tau(t)), tau'(t) = rate(t). The time warp does NOT change the
% marginal distribution of the carrier (Sk, Ku and the variance are preserved up
% to the interpolation error), but it modulates the zero-crossing rate block by
% block, which makes the feature CV_v0 a DESIGN VARIABLE (without the warp a
% multiplicative envelope does not move the zeros and CV_v0 carries only the
% counting statistics), while the realised q grows slightly (frequency
% modulation widens the spectrum, as in real records taken at a variable speed).
% Everything is measured on the realised signal by the same lib feature
% functions, so the train/inference consistency is structural.
%
% NUMERICAL SCHEME. The carrier is band-limited (IFFT synthesis), so the
% interpft upsampling by a factor of oversample is EXACT; a linear interpolation
% on the fine grid at the warped nodes tau(t_i) follows. The peak error is about
% (pi*f/(os*fs))^2/8: at f = 0.45*fs and os = 4 it is about 1.6% of the
% amplitude (the tail of the band), and the typical content lies much lower. The
% calling code MUST limit rate from above by the anti-aliasing margin (maximum
% instantaneous frequency <= 0.45*fs) - see the guard in gen_stat_nonstat.
%
% INPUT:  x - vector Nx1; rate - Nx1, rate>0 (normalised to mean = 1 HERE, so
%         the mean frequency and the duration are preserved and the modulation
%         is a pure variation); oversample - integer >= 1 (default 4).
% OUTPUT: xw - Nx1 warped signal (without re-centring, which is done by the
%         calling code as for all branch signals);
%         W  - diagnostics: .rate_cv, .rate_min, .rate_max, .os.
    if nargin < 3 || isempty(oversample), oversample = 4; end
    x = x(:); rate = rate(:);
    N = numel(x);
    assert(numel(rate) == N, 'fp_time_warp: the lengths of x and rate differ.');
    assert(all(isfinite(rate)) && all(rate > 0), 'fp_time_warp: rate must be finite and > 0.');
    os = max(1, round(oversample));
    rate = rate / mean(rate);                          % mean speed = 1
    W = struct('rate_cv', std(rate)/mean(rate), 'rate_min', min(rate), ...
               'rate_max', max(rate), 'os', os);
    % tau in units of the INDEX of the original grid [0 .. N-1]: tau(1)=0, the
    % step is proportional to rate.
    tau = cumsum(rate) - rate(1);
    tau = tau * ((N - 1) / max(tau(end), eps));        % exact landing of the end point
    if os > 1
        xf = real(interpft(x, os * N));                % band-limited upsampling; real():
        % protection against a numerical imaginary residue of the Hermitian
        % mirror (in MATLAB interpft of a real input is real and real() is an
        % identity; in other environments, e.g. Octave, a residue of about
        % 1e-16i breaks the sign comparisons).
    else
        xf = x;
    end
    pos = tau * os + 1;                                % positions on the fine grid (1-based)
    pos = min(max(pos, 1), os * N);                    % edge: interpft is periodic, clipping is safe
    i0 = floor(pos); i1 = min(i0 + 1, os * N);
    w1 = pos - i0;
    xw = (1 - w1) .* xf(i0) + w1 .* xf(i1);            % linear interpolation on the fine grid
end
