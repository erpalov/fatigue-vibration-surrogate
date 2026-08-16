function y = fp_sas(g, eps_sa, delta_sa)
% FP_SAS - sinh-arcsinh transform (Jones-Pewsey), ZMNL class 4:
% y = sinh(asinh(g)/delta - epsilon), followed by normalisation to zero mean and
% unit variance. delta<1 gives heavy tails (Ku>3); the sign of epsilon is
% opposite to the sign of Sk.
    y = sinh(asinh(g) / delta_sa - eps_sa);
    y = y - mean(y);
    s = std(y); if s <= 0, s = 1; end
    y = y / s;
end
