function [q, gamma_s, nu0] = fp_qgn_periodogram(x, fs)
% FP_QGN_PERIODOGRAM - q, gamma and nu0 from the moments of the one-sided Hann
% periodogram: m0,m1,m2,m4; gamma = sqrt(m2^2/(m0*m4)); q = sqrt(|1 -
% m1^2/(m0*m2)|). The definitions are identical to those of the generator and
% of the probe (one realisation per configuration).
    x = x(:); L = numel(x);
    win = hann(L); xw = (x - mean(x)) .* win; win_pow = sum(win.^2)/L;
    Xf = fft(xw); Pxx = (abs(Xf).^2)/(fs*L*win_pow);
    Nh = floor(L/2)+1; Pxx = Pxx(1:Nh); Pxx(2:end-1) = 2*Pxx(2:end-1);
    f = (0:Nh-1)'*(fs/L); df = f(2)-f(1);
    m0 = sum(Pxx)*df; m1 = sum(f.*Pxx)*df; m2 = sum(f.^2.*Pxx)*df; m4 = sum(f.^4.*Pxx)*df;
    if m0 > 0 && m2 > 0 && m4 > 0
        gamma_s = min(max(sqrt(m2^2/(m0*m4)), 0), 1);
        q = min(max(sqrt(abs(1 - m1^2/(m0*m2))), 0), 1);
        nu0 = sqrt(m2/m0);
    else
        gamma_s = NaN; q = NaN; nu0 = NaN;
    end
end
