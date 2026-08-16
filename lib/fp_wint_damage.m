function W = fp_wint_damage(x, fs, mat, P)
% FP_WINT_DAMAGE - damage through the Winterstein Gaussianisation with an
% INVERSE mapping of the amplitudes [method 3]. Primitive of the field
% validation stage.
%
% Idea: x(t) = mean + sigma_x*g(u(t)) with u Gaussian; the damage is computed by
% a spectral method in the u space and the amplitudes are mapped back:
%   D/T = nu * a^(-m) * INT_0^inf [sigma_x*max(gt(A), 0)]^m * p(A) dA,
% where p(A) is Rayleigh (nu = nu0(u)) or the Dirlik PDF in normalised amplitude
% (nu = nu_p(u)). The max(.,0) is needed because for |Sk|>0 one has gt(0) != 0
% and at small A the function gt may be negative - the contribution of such
% amplitudes is physically zero (and numerically negligible).
%
% INPUT: x - CENTRED signal of the window (physical units); fs - Hz;
%   mat: .a, .m; P:
%     .variant - 'hermite' | 'ranks' | 'naive';
%     .welch_nseg/.welch_overlap (6/0.5, as in the generator);
%     .da (0.005), .a_max (8) - grid of the integral (trapezoidal; the
%        convergence is checked by doubling the grid and is reported);
%     .qc_tol_Sk (0.1), .qc_tol_Ku (0.3), .qc_tol_sigma (0.1) - QC tolerances.
%
% VARIANTS:
%   'hermite' - cubic Winterstein polynomial (softening):
%       c4 = (sqrt(1+1.5(Ku-3))-1)/18, c3 = Sk/(6(1+6c4));
%       the normalisation gt = (g0-mu_g)/sigma_g uses mu_g/sigma_g computed BY
%       QUADRATURE over the standard normal law (cross-checked against the
%       analytical sigma_g = sqrt(1+2c3^2+6c4^2)); monotonicity is verified on
%       [-6,6] (non-monotonicity switches to the rank branch with a note); the
%       inverse mapping is a linear interpolation over a monotone grid of 4001
%       nodes u in [-8,8], with a linear extrapolation outside the grid and a
%       report of its share; Ku < 2.9 switches to the rank branch instead of a
%       hardening formulation (noted in W.branch);
%   'ranks'   - non-parametric: u = Phi^{-1}((rank-0.5)/N); an empirical
%       monotone map quantile(u) <-> quantile(x); the tail A > max(u) is a
%       linear extrapolation over the last decile of the map (the share of
%       damage coming from the extrapolated zone is reported);
%   'naive'   - damage of the Gaussianised signal (ranks-u * sigma_x) computed
%       by the spectral methods WITHOUT the inverse mapping - a DEMONSTRATION of
%       the underestimation caused by Gaussianisation, not a working method.
%
% OUTPUT W: .logDT_ray, .logDT_dk, .branch, .Sk_x, .Ku_x, .sigma_x, .c3, .c4,
%   .mu_g_quad, .sigma_g_quad, .sigma_g_analytic, .qc (Sk_u, Ku_u, sigma_u,
%   pass, pass_Sk, pass_Ku, pass_sigma), .moments_u (m0,m1,m2,m4,nu0,nup),
%   .conv_check_dec (largest |difference| when the grid is doubled),
%   .extrap_input_share (share of samples outside the grid/empirical map during
%   the inversion), .extrap_damage_share (share of damage coming from the
%   extrapolated amplitude zone).
    x = x(:);
    assert(all(isfinite(x)), 'fp_wint_damage: NaN/Inf in the input signal.');
    if ~isfield(P, 'welch_nseg'),    P.welch_nseg = 6;      end
    if ~isfield(P, 'welch_overlap'), P.welch_overlap = 0.5; end
    if ~isfield(P, 'da'),            P.da = 0.005;          end
    if ~isfield(P, 'a_max'),         P.a_max = 8;           end
    if ~isfield(P, 'qc_tol_Sk'),     P.qc_tol_Sk = 0.1;     end
    if ~isfield(P, 'qc_tol_Ku'),     P.qc_tol_Ku = 0.3;     end
    if ~isfield(P, 'qc_tol_sigma'),  P.qc_tol_sigma = 0.1;  end

    sx = std(x);
    xs = (x - mean(x)) / max(sx, eps);
    W = struct('logDT_ray', NaN, 'logDT_dk', NaN, 'branch', P.variant, ...
               'Sk_x', skewness(x), 'Ku_x', kurtosis(x), 'sigma_x', sx, ...
               'c3', NaN, 'c4', NaN, 'mu_g_quad', NaN, 'sigma_g_quad', NaN, ...
               'sigma_g_analytic', NaN, 'conv_check_dec', NaN, ...
               'extrap_input_share', 0, 'extrap_damage_share', 0);

    use_ranks = false; note = '';
    if strcmp(P.variant, 'hermite')
        if W.Ku_x < 2.9
            use_ranks = true; note = 'ranks_fallback_hardening';   % hardening zone: rank branch
        else
            c4 = (sqrt(1 + 1.5*(W.Ku_x - 3)) - 1) / 18;
            c3 = W.Sk_x / (6 * (1 + 6*c4));
            W.c3 = c3; W.c4 = c4;
            % Normalisation BY QUADRATURE over N(0,1) (not over the sample) plus
            % an analytical cross-check
            uq = linspace(-10, 10, 20001)';
            phi = exp(-uq.^2/2) / sqrt(2*pi);
            g0q = uq + c3*(uq.^2 - 1) + c4*(uq.^3 - 3*uq);
            W.mu_g_quad    = trapz(uq, g0q .* phi);
            W.sigma_g_quad = sqrt(max(trapz(uq, g0q.^2 .* phi) - W.mu_g_quad^2, eps));
            W.sigma_g_analytic = sqrt(1 + 2*c3^2 + 6*c4^2);
            % Inversion grid: 4001 nodes, u in [-8,8]
            ug = linspace(-8, 8, 4001)';
            gt = (ug + c3*(ug.^2 - 1) + c4*(ug.^3 - 3*ug) - W.mu_g_quad) / W.sigma_g_quad;
            in66 = (ug >= -6) & (ug <= 6);
            d66 = diff(gt(in66));
            if any(d66 <= 0)
                use_ranks = true; note = 'ranks_fallback_nonmono';  % non-monotone on [-6,6]
            else
                % Largest monotone segment of the grid that contains [-6,6]
                dall = diff(gt);
                i_lo = find(ug >= -6, 1, 'first'); i_hi = find(ug <= 6, 1, 'last');
                lo = i_lo; while lo > 1 && dall(lo-1) > 0, lo = lo - 1; end
                hi = i_hi; while hi < numel(ug) && dall(hi) > 0, hi = hi + 1; end
                useg = ug(lo:hi); gseg = gt(lo:hi);
                u_t = interp1(gseg, useg, xs, 'linear', 'extrap');
                W.extrap_input_share = mean(xs < gseg(1) | xs > gseg(end));
                gmap = @(av) interp1(useg, gseg, av, 'linear', 'extrap');
                W = local_wint_core(W, u_t, gmap, useg(end), sx, fs, mat, P);
                W.branch = 'hermite';
                return;
            end
        end
    end

    % --- Rank branch (either the main 'ranks' or the fallback from 'hermite') ----
    if strcmp(P.variant, 'ranks') || use_ranks
        Ns = numel(xs);
        u_t = norminv((tiedrank(xs) - 0.5) / Ns);
        xs_sorted = sort(xs);
        u_sorted  = norminv(((1:Ns)' - 0.5) / Ns);
        % Linear extrapolation of the tail over the last decile of the empirical map
        top = u_sorted >= quantile(u_sorted, 0.90);
        pf_hi = polyfit(u_sorted(top), xs_sorted(top), 1);
        u_max_emp = u_sorted(end);
        gmap = @(av) local_ranks_map(av, u_sorted, xs_sorted, u_max_emp, pf_hi);
        W = local_wint_core(W, u_t, gmap, u_max_emp, sx, fs, mat, P);
        if use_ranks, W.branch = note; else, W.branch = 'ranks'; end
        return;
    end

    % --- Naive variant: Gaussianisation WITHOUT the inverse mapping --------------
    if strcmp(P.variant, 'naive')
        Ns = numel(xs);
        u_t = norminv((tiedrank(xs) - 0.5) / Ns);
        W.qc = local_qc(u_t, P);
        [Pu, fu] = fp_welch_psd(sx * u_t, fs, P.welch_nseg, P.welch_overlap);
        [~, ~, ~, m0u, m1u, m2u, m4u] = fp_moments_from_psd(Pu, fu);
        W.moments_u = struct('m0', m0u, 'm1', m1u, 'm2', m2u, 'm4', m4u, ...
                             'nu0', sqrt(m2u/m0u), 'nup', sqrt(m4u/m2u));
        W.logDT_ray = fp_damage_bendat(m0u, m2u, mat.a, mat.m);
        W.logDT_dk  = fp_damage_dirlik(m0u, m1u, m2u, m4u, mat.a, mat.m);
        W.branch = 'naive';
        return;
    end
    error('fp_wint_damage: unknown variant "%s".', P.variant);
end

% --- Core: QC of the Gaussianity of u -> Welch moments -> damage integral --------
function W = local_wint_core(W, u_t, gmap, u_grid_max, sx, fs, mat, P)
    W.qc = local_qc(u_t, P);
    [Pu, fu] = fp_welch_psd(u_t, fs, P.welch_nseg, P.welch_overlap);
    [~, ~, nu0u, m0u, m1u, m2u, m4u] = fp_moments_from_psd(Pu, fu);
    nupu = sqrt(m4u / m2u);
    W.moments_u = struct('m0', m0u, 'm1', m1u, 'm2', m2u, 'm4', m4u, ...
                         'nu0', nu0u, 'nup', nupu);
    m = mat.m;
    [Ir1, Id1, ex1] = local_integrals(gmap, sx, m, m0u, m1u, m2u, m4u, P.da,   P.a_max, u_grid_max);
    [Ir2, Id2, ~  ] = local_integrals(gmap, sx, m, m0u, m1u, m2u, m4u, P.da/2, P.a_max, u_grid_max);
    W.logDT_ray = log10(nu0u) - m*log10(mat.a) + log10(max(Ir1, realmin));
    W.logDT_dk  = log10(nupu) - m*log10(mat.a) + log10(max(Id1, realmin));
    lr2 = log10(nu0u) - m*log10(mat.a) + log10(max(Ir2, realmin));
    ld2 = log10(nupu) - m*log10(mat.a) + log10(max(Id2, realmin));
    W.conv_check_dec = max(abs(W.logDT_ray - lr2), abs(W.logDT_dk - ld2));
    W.extrap_damage_share = ex1;
end

% --- Damage integrals over the amplitude grid (Rayleigh and Dirlik) --------------
function [I_ray, I_dk, extrap_share] = local_integrals(gmap, sx, m, m0, m1, m2, m4, da, a_max, u_grid_max)
    ag = (0:da:a_max)';
    S = sx * max(gmap(ag), 0);
    p_ray = ag .* exp(-ag.^2 / 2);
    I_ray = trapz(ag, S.^m .* p_ray);
    % Dirlik PDF in normalised amplitude z (coefficients as in fp_damage_dirlik)
    g2 = m2 / sqrt(m0 * m4);
    xm = (m1 / m0) * sqrt(m2 / m4);
    D1 = 2*(xm - g2^2) / (1 + g2^2);
    R  = (g2 - xm - D1^2) / (1 - g2 - D1 + D1^2);
    D2 = (1 - g2 - D1 + D1^2) / (1 - R);
    D3 = 1 - D1 - D2;
    Q  = 1.25*(g2 - D3 - D2*R) / D1;
    if ~isfinite(Q) || Q <= 0 || D1 <= 0 || R <= 0 || R >= 1
        p_dk = p_ray;                          % degeneracy -> Rayleigh limit (as in fp_damage_dirlik)
    else
        p_dk = (D1/Q)*exp(-ag/Q) + (D2*ag/R^2).*exp(-ag.^2/(2*R^2)) + D3*ag.*exp(-ag.^2/2);
    end
    I_dk = trapz(ag, S.^m .* p_dk);
    wex = ag > u_grid_max;                      % extrapolation zone of the map gt
    if I_ray > 0
        extrap_share = trapz(ag(wex), S(wex).^m .* p_ray(wex)) / I_ray;
        if isempty(ag(wex)) || nnz(wex) < 2, extrap_share = 0; end
    else
        extrap_share = 0;
    end
end

% --- Empirical rank map: interpolation plus a linear tail ------------------------
function g = local_ranks_map(av, u_sorted, xs_sorted, u_max_emp, pf_hi)
    g = interp1(u_sorted, xs_sorted, av, 'linear');
    hi = av > u_max_emp;
    g(hi) = polyval(pf_hi, av(hi));
    lo = av < u_sorted(1);                      % does not occur for av>=0 (u_min<0)
    if any(lo), g(lo) = xs_sorted(1); end
end

% --- QC of the Gaussianity of u(t): Sk about 0, Ku about 3, sigma about 1 --------
function qc = local_qc(u_t, P)
    qc = struct('Sk_u', skewness(u_t), 'Ku_u', kurtosis(u_t), 'sigma_u', std(u_t));
    qc.pass_Sk    = abs(qc.Sk_u)      <= P.qc_tol_Sk;
    qc.pass_Ku    = abs(qc.Ku_u - 3)  <= P.qc_tol_Ku;
    qc.pass_sigma = abs(qc.sigma_u-1) <= P.qc_tol_sigma;
    qc.pass = qc.pass_Sk && qc.pass_Ku && qc.pass_sigma;
end
