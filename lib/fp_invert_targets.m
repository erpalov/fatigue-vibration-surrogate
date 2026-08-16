function plan = fp_invert_targets(qT, SkT, KugT, CVt, u5, u6, u7, u_beta, CAL, P)
% FP_INVERT_TARGETS - INVERSION OF TARGETS -> GENERATOR CONTROLS (planner core).
% Shared by the main planner and by the densification rounds. The function does
% NOT touch the random number generator: all randomness arrives from the caller
% in the vectors u5..u7, u_beta (u5 is a Sobol coordinate; u6/u7/u_beta come
% from the client blending stream).
%
% (0) Choice of the envelope family: PROBABILISTIC blending at the junction of
%     the low-CV and high-CV sets. Inside the transition band P.blend_cv_band
%     the share of the high-CV set grows linearly from 0 to 1 (selected by u6);
%     outside the band the choice is deterministic. Within a set the family is
%     selected by u5 (different morphologies at the same CV).
%     Low CV: {1 linear, 2 switching, 4 gap}; high CV: {2 switching, 3 burst}.
% (1) Envelope depth from the target CV (for the selected family) plus
%     chi4(depth).
% (2) Decomposition of the global kurtosis: Ku_glob = Ku_marg*chi4 -> Ku_marg.
% (3) delta (sinh-arcsinh) from Ku_marg; epsilon from |Sk| (the sign of epsilon
%     is opposite to the sign of Sk).
% (4) ZMNL class from the achievability of the target pair (Sk, Ku_marg); the
%     class-2 (Winterstein) zone is set by P.class2_Sk_max / P.class2_Ku_max;
%     borderline targets fall to class 4 (sinh-arcsinh) by the residual rule.
% (5) PSD family: probabilistic blending single peak <-> bimodal inside the band
%     P.blend_q_band (selected by u7); on top of a part of the bimodal
%     candidates a coloured 1/f^beta shape is placed (every P.colored_every-th).
%     The shape parameter follows from the inversion of q_target: when CAL.q2d
%     is available a TWO-DIMENSIONAL map q_real(shape, delta_eff) is used, which
%     accounts for the spectral widening produced by the ZMNL transform
%     (delta_eff comes from the marginal Ku target); otherwise the
%     one-dimensional maps are used (delta not accounted for).
    N = numel(qT);
    % (0) envelope family with blending at the CV junction
    b1 = P.blend_cv_band(1); b2 = P.blend_cv_band(2);
    p_hi = min(max((CVt - b1) ./ max(b2 - b1, eps), 0), 1);
    is_hi = (u6 < p_hi);
    env_family = ones(N,1);
    map3 = [1 2 4]; s3 = min(floor(u5*3), 2) + 1;
    env_family(~is_hi) = map3(s3(~is_hi));
    env_family(is_hi)  = 2*(u5(is_hi) < 0.5) + 3*(u5(is_hi) >= 0.5);
    % (1) envelope depth and chi4 per family
    env_depth = zeros(N,1); chi4_t = ones(N,1);
    for e = 1:numel(CAL.env)
        sel = (env_family == e);
        if any(sel)
            dep = fp_lut(CVt(sel), CAL.env(e).cv, CAL.env(e).depth, 0.5);
            env_depth(sel) = dep;
            chi4_t(sel)    = fp_lut(dep, CAL.env(e).depth, CAL.env(e).chi4, 1.0);
        end
    end
    % (2) decomposition of the global kurtosis
    Ku_marg = min(max(KugT ./ max(chi4_t, 1), P.Kmf), P.Kmc);
    % (3) delta and epsilon of the sinh-arcsinh transform
    delta_sas = fp_lut(Ku_marg, CAL.sas_Ku, CAL.sas_delta, 1.0);
    eps_mag   = fp_lut(abs(SkT), CAL.sas_Sk, CAL.sas_eps, 0.0);
    eps_sas   = -sign(SkT) .* eps_mag;      % epsilon<0 gives Sk>0
    % (4) ZMNL class from the achievability of the target pair (Sk, Ku_marg)
    zmnl_class = 4*ones(N,1);                                   % default: sinh-arcsinh
    gmask = (Ku_marg < 3.2) & (abs(SkT) < 0.15);                % Gaussian
    zmnl_class(gmask) = 1;
    wmask = ~gmask & (abs(SkT) <= P.class2_Sk_max) & (Ku_marg <= P.class2_Ku_max);  % Winterstein
    zmnl_class(wmask) = 2;
    lmask = ~gmask & ~wmask & (abs(SkT) > 1.0) & (Ku_marg <= 1.5*SkT.^2 + 4);  % lognormal (skew)
    zmnl_class(lmask) = 3;
    % Class-specific Sk: Winterstein clips |Sk|<=1; the Gaussian class has Sk=0;
    % the remaining classes keep the target value
    Sk_class = SkT;
    Sk_class(zmnl_class==2) = sign(SkT(zmnl_class==2)).*min(abs(SkT(zmnl_class==2)), 1.0);
    Sk_class(zmnl_class==1) = 0;
    % (5) PSD family with blending inside the q band; coloured noise on top of
    % part of the bimodal candidates
    qb1 = P.blend_q_band(1); qb2 = P.blend_q_band(2);
    p_bi = min(max((qT - qb1) ./ max(qb2 - qb1, eps), 0), 1);
    psd_family = ones(N,1);
    psd_family(u7 < p_bi) = 2;
    override = (mod((1:N)', P.colored_every) == 0) & (psd_family == 2);
    psd_family(override) = 3;
    psd_param = zeros(N,1);
    u  = (psd_family == 1); bm = (psd_family == 2); cl = (psd_family == 3);
    if P.use_q2d && isfield(CAL, 'q2d')
        % delta_eff is the actual strength of the ZMNL spectral widening: for
        % class 4 it is its own delta; for classes 1-3 it is a proxy through the
        % same A1 map evaluated at Ku_marg (delta_sas has already been computed
        % from Ku_marg for ALL rows).
        delta_eff = delta_sas;
        psd_param(u)  = local_invert_q2d(qT(u),  delta_eff(u),  CAL.q2d.delta_grid, CAL.q2d.rho_grid, CAL.q2d.q_uni, 0.2);
        psd_param(bm) = local_invert_q2d(qT(bm), delta_eff(bm), CAL.q2d.delta_grid, CAL.q2d.sep_grid, CAL.q2d.q_bi, 80);
    else
        psd_param(u)  = fp_lut(qT(u),  CAL.psd_q_uni, CAL.psd_rho, 0.2);
        psd_param(bm) = fp_lut(qT(bm), CAL.psd_q_bi,  CAL.psd_sep, 80);
    end
    psd_param(cl) = 0.5 + 2.0*u_beta(cl);   % beta in [0.5,2.5] from the blending stream
    plan = struct('psd_family',psd_family,'psd_param',psd_param,'zmnl_class',zmnl_class, ...
                  'delta_sas',delta_sas,'eps_sas',eps_sas,'Sk_class',Sk_class, ...
                  'Ku_marg_target',Ku_marg,'env_depth',env_depth,'chi4_target',chi4_t, ...
                  'env_family',env_family);
end

% --- Inversion through the 2-D map: at a fixed delta_eff the map row q(shape) -
% is interpolated along the delta axis and then inverted along the shape axis
% (cummax monotonisation - q grows with rho/separation; the target is clipped
% into the achievable range of the row).
function x = local_invert_q2d(q_t, delta_eff, dgrid, xgrid, Q2, def)
    x = zeros(numel(q_t), 1);
    if isempty(q_t), return; end
    dgrid = dgrid(:); xgrid = xgrid(:)';
    de = min(max(delta_eff(:), dgrid(1)), dgrid(end));
    Qrows = interp1(dgrid, Q2, de);          % [n x numel(xgrid)]
    if numel(de) == 1, Qrows = reshape(Qrows, 1, []); end
    for ii = 1:numel(q_t)
        qr = cummax(Qrows(ii, :));
        x(ii) = fp_lut(q_t(ii), qr, xgrid, def);
    end
end
