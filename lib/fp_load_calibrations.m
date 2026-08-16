function [CAL, src, MAPS] = fp_load_calibrations(cfg)
% FP_LOAD_CALIBRATIONS - calibrations of the inversion "target -> generator
% control": built-in fallback, overridden by the probe maps
% (achievability_maps.mat), plus the two-dimensional map q_real(PSD shape,
% delta) when it is present (MAPS.q2d -> CAL.q2d).
% src: 'maps' | 'fallback'. MAPS is an empty struct when no maps are available.
% NOTE: the fallback depth/CV relations were measured on coarse blocks; for a
% production run the probe (stage 1) MUST be executed first, its merge
% overrides the fallback.
    CAL = local_fallback_cal();
    MAPS = struct(); src = 'fallback';
    fmaps = fullfile(cfg.paths.data, cfg.files.maps);
    if cfg.gen.use_maps && exist(fmaps, 'file')
        Sload = load(fmaps); MAPS = Sload.MAPS;
        CAL = local_merge(CAL, MAPS);        % probe maps override the fallback
        src = 'maps';
        if cfg.gen.use_q2d && isfield(MAPS, 'q2d') && ~isempty(fieldnames(MAPS.q2d))
            CAL.q2d = MAPS.q2d;              % 2-D inversion of q accounting for delta
        end
    end
end

% --- Built-in inversion calibrations (fallback when the probe was not run) ----
% The sinh-arcsinh relations (delta->Ku, epsilon->Sk) and the single peak
% (rho->q) were calibrated with a numerical prototype and are reliable. The
% switching/burst/gap envelopes (depth->CV, chi4) are provisional engineering
% estimates (the linear trend is calibrated exactly).
function CAL = local_fallback_cal()
    CAL = struct();
    CAL.sas_delta = [2.0 1.5 1.2 1.0 0.85 0.7 0.6 0.5 0.45 0.4 0.35 0.3];
    CAL.sas_Ku    = [2.32 2.47 2.69 3.00 3.45 4.38 5.70 8.61 11.53 16.79 27.42 52.77];
    CAL.sas_eps   = [0 0.2 0.4 0.6 0.8 1.0 1.2];
    CAL.sas_Sk    = [0 0.564 1.050 1.419 1.678 1.850 1.95];    % |Sk|; the sign is handled separately
    dep = [0 0.1 0.2 0.3 0.4 0.5 0.6 0.7 0.8 0.9 0.95];
    CAL.env(1).name='linear';    CAL.env(1).depth=dep;
    CAL.env(1).cv  =[0.000 0.030 0.064 0.102 0.145 0.193 0.248 0.312 0.386 0.474 0.524];
    CAL.env(1).chi4=[1.000 1.004 1.016 1.041 1.080 1.139 1.220 1.328 1.463 1.623 1.710];
    CAL.env(2).name='switching'; CAL.env(2).depth=dep;
    CAL.env(2).cv  =[0.000 0.053 0.111 0.177 0.251 0.334 0.430 0.540 0.669 0.820 0.907];
    CAL.env(2).chi4=[1.000 1.011 1.048 1.117 1.221 1.360 1.524 1.697 1.852 1.961 1.990];
    CAL.env(3).name='burst';     CAL.env(3).depth=dep;
    CAL.env(3).cv  =[0.517 0.597 0.647 0.734 0.836 0.950 1.163 1.434 1.719 2.228 2.228];
    CAL.env(3).chi4=[1.838 2.085 2.146 2.535 3.002 4.105 5.647 8.048 8.541 10.173 10.173];
    CAL.env(4).name='gap';       CAL.env(4).depth=dep;
    CAL.env(4).cv  =[0.000 0.048 0.101 0.156 0.220 0.278 0.352 0.426 0.502 0.592 0.656];
    CAL.env(4).chi4=[1.000 1.009 1.038 1.085 1.155 1.221 1.316 1.390 1.443 1.487 1.518];
    CAL.psd_rho   = [0.025 0.075 0.2 0.5 0.9 1.25];
    CAL.psd_q_uni = [0.018 0.054 0.141 0.327 0.46 0.511];
    CAL.psd_sep   = [10 40 80 120 180 200];
    CAL.psd_q_bi  = [0.120 0.322 0.453 0.511 0.563 0.58];
end

% --- Overriding the fallback with the probe maps ------------------------------
function CAL = local_merge(CAL, MAPS)
    if isfield(MAPS,'sas_delta_grid'), CAL.sas_delta=MAPS.sas_delta_grid(:)'; CAL.sas_Ku=MAPS.sas_Ku_grid(:)'; end
    if isfield(MAPS,'sas_eps_grid'),   CAL.sas_eps=MAPS.sas_eps_grid(:)';     CAL.sas_Sk=abs(MAPS.sas_Sk_grid(:)'); end
    if isfield(MAPS,'env')
        for e=1:min(numel(MAPS.env), numel(CAL.env))
            CAL.env(e).depth=MAPS.env(e).depth_grid; CAL.env(e).cv=MAPS.env(e).cv_grid; CAL.env(e).chi4=MAPS.env(e).chi4_grid;
        end
    end
    if isfield(MAPS,'psd_w_grid'),   CAL.psd_rho=MAPS.psd_w_grid(:)'/40; CAL.psd_q_uni=MAPS.psd_q_grid(:)'; end
    if isfield(MAPS,'psd_sep_grid'), CAL.psd_sep=MAPS.psd_sep_grid(:)';  CAL.psd_q_bi=MAPS.psd_qsep_grid(:)'; end
end
