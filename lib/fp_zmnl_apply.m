function [x_norm, Sk_target_used] = fp_zmnl_apply(x_base, zmnl_class, delta_sas, eps_sas, Sk_class, Ku_marg_target, Sk_full_target)
% FP_ZMNL_APPLY - zero-memory non-linear transform of the Gaussian carrier
% according to the class of the plan. Shared primitive (the generator; for class
% 4 the shapes coincide with the probe calibration).
%   1 - identity (Gaussian);
%   2 - cubic Hermite polynomial (Winterstein), zone of moderate Sk/Ku;
%   3 - lognormal ICDF (strong skewness; sigma_ln from the Cardano formula);
%   4 - sinh-arcsinh (continuous Ku through the single knob delta; the skewness
%       is set by epsilon).
    switch zmnl_class
        case 1 % Gaussian (Ku about 3, Sk about 0)
            x_norm = x_base; Sk_target_used = 0;
        case 2 % Winterstein (Hermite)
            Ku_t = min(max(Ku_marg_target, 3.05), 7.0);
            c4 = (sqrt(1 + 1.5 * (Ku_t - 3)) - 1) / 18;
            c3 = Sk_class / (6 * (1 + 6 * c4));
            g_ng = x_base + c3 .* (x_base.^2 - 1) + c4 .* (x_base.^3 - 3 .* x_base);
            g_ng = g_ng - mean(g_ng);
            x_norm = g_ng / std(g_ng);
            Sk_target_used = Sk_class;
        case 3 % Lognormal ICDF (sigma through the Cardano solution)
            Sk_tg = Sk_class; sgn = sign(Sk_tg); if sgn == 0, sgn = 1; end
            K = abs(Sk_tg);
            if K < 1e-6
                sigma_ln = 1e-3;
            else
                A_card = (K/2 + sqrt(K^2/4 + 1))^(1/3);
                s_root = A_card - 1/A_card;
                sigma_ln = sqrt(log(1 + s_root^2));
            end
            u = normcdf(x_base); u = min(max(u, 1e-9), 1 - 1e-9);
            X_ln = logninv(u, 0, sigma_ln);
            mean_ln = exp(sigma_ln^2 / 2);
            var_ln  = (exp(sigma_ln^2) - 1) * exp(sigma_ln^2);
            Y_ln = (X_ln - mean_ln) / sqrt(var_ln);
            x_norm = sgn * Y_ln;
            Sk_target_used = Sk_tg;
        case 4 % Sinh-arcsinh: delta from Ku_marg, epsilon from Sk (map inversion)
            y_sa = sinh(asinh(x_base) / delta_sas - eps_sas);
            y_sa = y_sa - mean(y_sa);
            x_norm = y_sa / std(y_sa);
            Sk_target_used = Sk_full_target;
        otherwise % safeguard: an unforeseen class falls back to the Gaussian carrier
            x_norm = x_base; Sk_target_used = 0;
    end
end
