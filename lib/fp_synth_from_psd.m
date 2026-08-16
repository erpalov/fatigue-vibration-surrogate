function [x, parseval_ratio] = fp_synth_from_psd(Gx, freq, fs, N_time, dc_nyquist_full_variance)
% FP_SYNTH_FROM_PSD - synthesis of a realisation with unit RMS from a one-sided
% PSD by the spectral representation method (IFFT, Hermitian mirror
% X(N-k)=conj(X(k)), real DC and Nyquist bins). Shared primitive of the probe
% and of the generator.
% NOTE: the phases are drawn from the CURRENT global random stream (the calling
% code is responsible for selecting the Threefry substream) - this preserves the
% generator determinism "substream = ProcessID".
% Returns x (zero mean, unit RMS) and the Parseval ratio var(g)/m0 BEFORE the
% normalisation (control of the energy accuracy of the synthesis).
    if nargin < 5, dc_nyquist_full_variance = false; end
    L = numel(freq);
    df = freq(2) - freq(1);
    m0_base = sum(Gx * df);
    Gxx = Gx; Gxx(2:L-1) = Gxx(2:L-1) / 2;
    Ax = sqrt(max(Gxx, 0) * N_time * fs);
    fik = 2 * pi * rand(L, 1);
    Xpos = Ax .* exp(1i * fik);
    if dc_nyquist_full_variance
        if Ax(1)   > 0, Xpos(1)   = Ax(1)   * sign(randn); else, Xpos(1)   = 0; end
        if Ax(end) > 0, Xpos(end) = Ax(end) * sign(randn); else, Xpos(end) = 0; end
    else
        Xpos(1) = real(Xpos(1)); Xpos(end) = real(Xpos(end));
    end
    Xk = [Xpos; conj(Xpos(L-1:-1:2))];
    g = real(ifft(Xk));
    g = g - mean(g);
    if m0_base > 0
        parseval_ratio = var(g) / m0_base;
    else
        parseval_ratio = NaN;
    end
    s = std(g); if s <= 0, s = 1; end
    x = g / s;
end
