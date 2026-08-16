function W = fp_wint_hermite_analytic(RMS, nu0, gam, q, Sk, Ku, a, b, P)
% FP_WINT_HERMITE_ANALYTIC - non-Gaussian spectral baseline of the method
% comparison stage: damage from the transformed-Gaussian model of Winterstein,
% computed FROM THE DATASET FEATURES (without time realisations).
%
% RELATION TO fp_wint_damage (field validation stage). The mapping formulae are
% IDENTICAL to the 'hermite' branch of fp_wint_damage:
% c4 = (sqrt(1+1.5(Ku-3))-1)/18, c3 = Sk/(6(1+6c4)),
% g0(u) = u + c3(u^2-1) + c4(u^3-3u), normalisation gt = g0/sigma_g,
% sigma_g = sqrt(1+2c3^2+6c4^2) (analytical; mu_g = 0 identically), and the
% damage is
%   D/T = nu * a^(-m) * INT_0^inf [RMS * max(gt(A),0)]^m * p(A) dA,
% where p(A) is Rayleigh (nu = nu0) or the Dirlik PDF in normalised amplitude
% (nu = nu_p = nu0/gamma). There is exactly ONE difference from the field
% validation stage, and it is declared: the moments of the Gaussian carrier are
% not taken from the Welch PSD of the Gaussianised signal but RECONSTRUCTED from
% the features of the row (fp_reconstruct_moments) - the standard assumption of
% the "spectrum plus Hermite marginal" line (Winterstein 1988; couplings with
% Dirlik/Tovo-Benasciutti in Benasciutti-Tovo and successors): a monotone g
% barely changes the zeros and the peak rate of the carrier.
%
% RANGE OF VALIDITY (softening, monotonicity of the cubic):
%   Ku >= 3  AND  c3^2 < 3*c4  (for Ku=3 only Sk=0 is valid - the identity);
% outside it W.valid=false and the damage is NaN (the method comparison stage
% reports the share and builds a separate table on the submask - the common mask
% of the main table is NOT narrowed).
%
% INPUT: n-by-1 vectors: RMS (MPa), nu0 (Hz), gam=alpha2, q (Vanmarcke), Sk, Ku,
%   a (MPa), b (<0, m=-1/b); P (optional): .da (0.005), .a_max (8), .chunk (4000).
% OUTPUT W: .logDT_ray, .logDT_dk (n-by-1, log10(D/T)); .valid (n-by-1 logical);
%   .share_dirlik_guard - share of rows where the Dirlik coefficients fell into
%   the guard (degeneracy -> pure Rayleigh term D3=1, as in fp_damage_dirlik).
    if nargin < 9 || isempty(P), P = struct(); end
    if ~isfield(P,'da'),    P.da = 0.005; end
    if ~isfield(P,'a_max'), P.a_max = 8;  end
    if ~isfield(P,'chunk'), P.chunk = 4000; end
    RMS=RMS(:); nu0=nu0(:); gam=gam(:); q=q(:); Sk=Sk(:); Ku=Ku(:); a=a(:); b=b(:);
    n = numel(RMS);
    m = -1 ./ b;

    % --- Hermite coefficients and validity (vectorised) -----------------------
    c4 = (sqrt(max(1 + 1.5*(Ku - 3), 0)) - 1) / 18;
    c3 = Sk ./ (6 * (1 + 6*c4));
    sigma_g = sqrt(1 + 2*c3.^2 + 6*c4.^2);
    softening = (Ku >= 3);
    mono = (c4 > 0 & c3.^2 < 3*c4 .* (1 - 1e-9)) | (c4 <= 0 & abs(c3) < 1e-12);
    fin  = isfinite(RMS)&isfinite(nu0)&isfinite(gam)&isfinite(q)&isfinite(Sk)& ...
           isfinite(Ku)&isfinite(a)&isfinite(b) & RMS>0 & nu0>0 & gam>0 & gam<=1 & ...
           q>=0 & q<1 & a>0 & m>0;
    valid = softening & mono & fin;

    W = struct('logDT_ray', nan(n,1), 'logDT_dk', nan(n,1), 'valid', valid, ...
               'share_dirlik_guard', 0, 'da', P.da, 'a_max', P.a_max);
    if ~any(valid), return; end

    % --- Amplitude grid and the basic PDF terms -------------------------------
    A  = (P.da:P.da:P.a_max);                  % 1-by-nA (A=0 contributes nothing)
    nA = numel(A);
    pdf_ray_row = A .* exp(-A.^2/2);           % Rayleigh(1), 1-by-nA

    % --- Dirlik parameters from the features (as in fp_damage_dirlik) ---------
    alpha1 = sqrt(max(1 - q.^2, 0));
    alpha2 = gam;
    xm = alpha1 .* alpha2;                     % (m1/m0)*sqrt(m2/m4) in normalised form
    D1 = 2*(xm - alpha2.^2) ./ max(1 + alpha2.^2, eps);
    R  = (alpha2 - xm - D1.^2) ./ max(1 - alpha2 - D1 + D1.^2, eps);
    D2 = (1 - alpha2 - D1 + D1.^2) ./ max(1 - R, eps);
    D3 = 1 - D1 - D2;
    Qd = 1.25*(alpha2 - D3 - D2.*R) ./ max(D1, eps);
    bad_dk = ~( D1 > 0 & D1 < 1 & D2 >= 0 & D3 >= 0 & Qd > 0 & R > 0 & R < 1 );
    % Guard as in fp_damage_dirlik: degeneracy -> narrow-band limit (D3=1)
    D1(bad_dk) = 0; D2(bad_dk) = 0; D3(bad_dk) = 1;
    Qd(bad_dk) = 1; R(bad_dk) = 0.5;
    W.share_dirlik_guard = mean(bad_dk(valid));
    nu_p = nu0 ./ max(gam, eps);

    % --- Chunk-wise integration (matrix chunk-by-nA) --------------------------
    iv = find(valid);
    for c0 = 1:P.chunk:numel(iv)
        ii = iv(c0:min(c0+P.chunk-1, numel(iv)));
        nc = numel(ii);
        Am = repmat(A, nc, 1);                                 % nc-by-nA
        gt = (Am + c3(ii).*(Am.^2 - 1) + c4(ii).*(Am.^3 - 3*Am)) ./ sigma_g(ii);
        gt = max(gt, 0);
        core = gt .^ m(ii);                                    % [gt+]^m, nc-by-nA
        % Rayleigh: I = INT core * p_ray dA
        I_ray = (core * (pdf_ray_row(:) * P.da));              % nc-by-1 (trapezoidal ~ Riemann, da is small)
        % Dirlik: p(Z) = D1/Q e^{-Z/Q} + D2*Z/R^2 e^{-Z^2/2R^2} + D3*Z e^{-Z^2/2}
        Pdk = (D1(ii)./Qd(ii)) .* exp(-Am ./ Qd(ii)) + ...
              (D2(ii)./(R(ii).^2)) .* Am .* exp(-Am.^2 ./ (2*R(ii).^2)) + ...
              D3(ii) .* repmat(pdf_ray_row, nc, 1);
        I_dk = sum(core .* Pdk, 2) * P.da;
        lgRA = m(ii) .* log10(RMS(ii) ./ a(ii));
        W.logDT_ray(ii) = log10(max(nu0(ii),  realmin)) + lgRA + log10(max(I_ray, realmin));
        W.logDT_dk(ii)  = log10(max(nu_p(ii), realmin)) + lgRA + log10(max(I_dk,  realmin));
    end
end
