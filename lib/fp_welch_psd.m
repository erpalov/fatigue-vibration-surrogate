function [Pxx, f_psd] = fp_welch_psd(x, fs, nseg, overlap)
% FP_WELCH_PSD - one-sided PSD estimate by the Welch method (Hann window).
% Single primitive used by all stages.
    x = x(:); N = numel(x); nseg = max(round(nseg), 1);
    L_seg = floor(N / (1 + (nseg-1)*(1-overlap))); L_seg = max(L_seg, 16);
    if L_seg >= N, L_seg = N; step = N; nseg = 1; else, step = max(1, floor(L_seg*(1-overlap))); end %#ok<NASGU>
    win = hann(L_seg); win_pow = sum(win.^2)/L_seg; N_half = floor(L_seg/2)+1;
    Pacc = zeros(N_half,1); k = 0; start = 1;
    while start + L_seg - 1 <= N
        seg = x(start:start+L_seg-1); seg = seg - mean(seg); sw = seg.*win;
        Xf = fft(sw); P = (abs(Xf).^2)/(fs*L_seg*win_pow);
        P = P(1:N_half); P(2:end-1) = 2*P(2:end-1); Pacc = Pacc + P; k = k+1; start = start + step;
    end
    if k == 0
        seg = x - mean(x); sw = seg.*hann(N); wp = sum(hann(N).^2)/N; Xf = fft(sw);
        P = (abs(Xf).^2)/(fs*N*wp); Nh = floor(N/2)+1; Pxx = P(1:Nh); Pxx(2:end-1)=2*Pxx(2:end-1);
        f_psd = (0:Nh-1)'*(fs/N); return;
    end
    Pxx = Pacc/k; f_psd = (0:N_half-1)'*(fs/L_seg);
end
