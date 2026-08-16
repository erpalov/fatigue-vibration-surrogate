function [gamma_spec, q_vanmarcke, nu0_spec, m0, m1, m2, m4] = fp_moments_from_psd(Pxx, f_psd)
% FP_MOMENTS_FROM_PSD - spectral moments m0..m4 and shape descriptors:
% gamma (irregularity factor), q (Vanmarcke parameter), nu0 (zero-crossing rate).
% The definitions are identical to the generator core (the clips to [0,1] are
% kept).
    df_psd = f_psd(2) - f_psd(1);
    m0 = sum(Pxx)*df_psd;            m1 = sum(f_psd.*Pxx)*df_psd;
    m2 = sum((f_psd.^2).*Pxx)*df_psd; m4 = sum((f_psd.^4).*Pxx)*df_psd;
    if m0 > 0 && m2 > 0 && m4 > 0
        gamma_spec  = min(max(sqrt(m2^2/(m0*m4)), 0), 1);
        q_vanmarcke = min(max(sqrt(abs(1 - (m1^2)/(m0*m2))), 0), 1);
        nu0_spec    = sqrt(m2/m0);
    else
        gamma_spec = NaN; q_vanmarcke = NaN; nu0_spec = NaN;
    end
end
