function R = achievability_probe(cfg)
%% =========================================================================
% achievability_probe.m - ACHIEVABILITY PROBE OF THE PREDICTOR SPACE
% (stage 1 of the pipeline; called by run_pipeline.m or standalone without an
% argument)
%
% PURPOSE. It measures WHICH quadruples (q, Ku, Sk, CV_RMS) are physically
% achievable with the complete chain "PSD -> IFFT -> ZMNL -> envelope", and HOW
% the generator controls map into the predictors. It computes ONLY this
% quadruple (plus nu0 and gamma) from ONE realisation per configuration, WITHOUT
% intensity levels, WITHOUT rainflow and WITHOUT Miner summation.
%
% KEY FACT: the ZMNL transform does NOT preserve the PSD - a strong
% non-linearity (high Ku) WIDENS the spectrum and raises q. That is why the
% probe builds, in addition to the one-dimensional maps, a TWO-DIMENSIONAL map
% q_real(PSD shape, delta): the generator then inverts q taking the actual delta
% into account instead of using the purely Gaussian curve (sweep A5).
%
% OUTPUT: achievability_maps.mat with the structure MAPS:
%   .sas_delta_grid/.sas_Ku_grid, .sas_eps_grid/.sas_Sk_grid - ZMNL inversions;
%   .env(k).name/.depth_grid/.cv_grid/.chi4_grid - depth -> CV_RMS, chi4;
%   .psd_w_grid/.psd_q_grid, .psd_sep_grid/.psd_qsep_grid - 1-D inversions of q;
%   .q2d.delta_grid/.rho_grid/.q_uni/.sep_grid/.q_bi - 2-D map q(shape, delta);
%   .region - the cloud (q,Ku,Sk,CV_RMS,gamma), hull volumes (a reference clip of
%             30 and the single clip cfg.clip.Ku), internal gaps at the single
%             clip;
%   .meta - parameters/seed/version.
% In addition: the stage log, figures (PNG 300 dpi + PDF) registered in
% figures_index.csv and the machine-readable summary
% results/probe_summary_<vtag>.(mat|json).
%
% Requires the Statistics and Machine Learning Toolbox (sobolset, skewness,
% kurtosis, rms), Signal Processing (hann) and Parallel Computing (parfor over
% the cloud). Fully reproducible from cfg.seeds.probe.
% KEY CONVENTIONS OF THE PROBE:
%   * The bimodal PSD uses the SHARED primitive lib/fp_psd_bimodal
%     ("low-frequency dominant mode plus a weak high-frequency mode", with the
%     variance share kappa(sep) decreasing with the separation): the maps
%     q_bi(sep) and the achievability cloud reach q about 0.93, which covers the
%     field range q = 0.77-0.91 (all-terrain vehicle, loader). The separation
%     grids go up to 220 Hz (reference low-frequency centre 8 Hz,
%     fc2 <= 228 <= 0.45*fs).
%   * The frequency-axis scale fscale of the generator does NOT enter the maps:
%     q/Ku/Sk/CV are scale invariant, so the calibrations on the reference axis
%     stay exact for any fscale. The frequency-modulating time warp is not
%     included in the cloud: it moves the realised q UPWARDS, so K3 may slightly
%     exceed the coverage estimate, which is conservative for the conclusion
%     about the coverage.
%% =========================================================================

%% --- Standalone start and initialisation ---------------------------------
if nargin < 1
    addpath(fullfile(fileparts(mfilename('fullpath')), 'lib'));
    cfg = pipeline_config();
    cfg.run = fp_run_init(cfg, 'probe_standalone');
end
LG = fp_log_open(cfg, 'stage1_probe');
t_stage = tic;

fs          = cfg.signal.fs;        % [CRITICAL] the same rate as in the generator
T_total     = cfg.signal.T_total;   % [CRITICAL] the same duration
master_seed = cfg.seeds.probe;      % separate seed of the probe (disjoint from the generator)
N_cloud     = cfg.probe.N_cloud;
N_sweep     = cfg.probe.N_sweep;
KuClip      = cfg.clip.Ku;          % SINGLE clip of Ku (probe/generator/K3)

N_time = T_total*fs; N_time = N_time + mod(N_time,2);
freq_vec = (0:(N_time/2))' * (fs/N_time);
rng(master_seed, 'twister');

fp_log(LG, 'info', 'ACHIEVABILITY PROBE %s: fs=%d Hz, T=%d s, samples per signal=%d', ...
       cfg.version.probe, fs, T_total, N_time);
fp_log(LG, 'info', 'Cloud: %d configurations | sweeps: %d nodes | single clip Ku=%g', ...
       N_cloud, N_sweep, KuClip);

MAPS = struct();

%% =========================================================================
% PART A. 1-D CALIBRATION SWEEPS (inversion maps for the generator)
% Every sweep keeps the other controls at their reference values and varies one
% of them, measuring the realised statistic. The generator inverts these tables
% by interpolation. Synthesis, ZMNL, envelopes and statistics come from the
% SHARED lib primitives of the generator; the random stream is set before every
% call (determinism of the sweep nodes through the seed).
% =========================================================================

% --- A1. sinh-arcsinh: delta -> Ku (symmetric case, epsilon=0) -----------
fp_log(LG, 'info', 'A1. Sweep of the sinh-arcsinh delta -> Ku ...');
delta_grid = linspace(0.30, 2.00, N_sweep);
Ku_sas = nan(size(delta_grid));  Sk_sas0 = nan(size(delta_grid));
g_ref = local_synth_seeded(exp(-((freq_vec-80)/40).^2), freq_vec, fs, N_time, master_seed+1); % wide carrier (pure ZMNL)
for k = 1:numel(delta_grid)
    y = fp_sas(g_ref, 0.0, delta_grid(k));
    Ku_sas(k) = kurtosis(y); Sk_sas0(k) = skewness(y);
end
MAPS.sas_delta_grid = delta_grid; MAPS.sas_Ku_grid = Ku_sas;
fp_log(LG, 'info', '   delta in [%.2f,%.2f] -> Ku in [%.2f,%.2f]', delta_grid(1), delta_grid(end), min(Ku_sas), max(Ku_sas));

% --- A2. sinh-arcsinh: epsilon -> Sk at the reference delta=0.7 ----------
fp_log(LG, 'info', 'A2. Sweep of the sinh-arcsinh epsilon -> Sk (delta=0.7) ...');
eps_grid = linspace(0.0, 1.2, N_sweep);
Sk_sas = nan(size(eps_grid));
for k = 1:numel(eps_grid)
    y = fp_sas(g_ref, eps_grid(k), 0.70);
    Sk_sas(k) = skewness(y);
end
MAPS.sas_eps_grid = eps_grid; MAPS.sas_Sk_grid = Sk_sas;   % Sk<0 for epsilon>0 (as in the generator)
fp_log(LG, 'info', '   epsilon in [%.2f,%.2f] -> |Sk| up to %.2f', eps_grid(1), eps_grid(end), max(abs(Sk_sas)));

% --- A3. Envelopes: depth -> CV_RMS and chi4 (per family) ----------------
% CV_RMS is measured on THE SAME adaptive blocks as in the generator
% (fp_block_stats); chi4 = E[A^4]/E[A^2]^2 is the multiplier of the global
% kurtosis (Ku_Z = Ku_x*chi4).
fp_log(LG, 'info', 'A3. Envelope sweeps: depth -> CV_RMS, chi4 ...');
x_carrier = local_synth_seeded(exp(-((freq_vec-40)/8).^2), freq_vec, fs, N_time, master_seed+2); % narrow carrier
t_vec = (0:N_time-1)'/fs;
f_dom_ref = 40;  N_win_ref = min(max(round(100*fs/f_dom_ref), fs), floor(N_time/4));
env_names_probe = {'linear','switching','burst','gap'};
depth_grid = linspace(0.0, 1.0, N_sweep);
MAPS.env = struct('name',{},'depth_grid',{},'cv_grid',{},'chi4_grid',{});
for e = 1:numel(env_names_probe)
    cvv = nan(size(depth_grid)); ch4 = nan(size(depth_grid));
    for k = 1:numel(depth_grid)
        local_set_stream(master_seed + 100*e + k);
        A = fp_envelope_family(e, depth_grid(k), t_vec, T_total, fs);
        Z = x_carrier .* A;  Z = Z - mean(Z);
        bs = fp_block_stats(Z, N_win_ref, fs, T_total);
        cvv(k) = bs.CV_RMS;
        A2 = A.^2; ch4(k) = mean(A.^4)/max(mean(A2),eps)^2;
    end
    MAPS.env(e).name = env_names_probe{e};
    MAPS.env(e).depth_grid = depth_grid;
    MAPS.env(e).cv_grid = cvv;
    MAPS.env(e).chi4_grid = ch4;
    fp_log(LG, 'info', '   %-10s: CV_RMS up to %.2f | chi4 up to %.2f', env_names_probe{e}, max(cvv), max(ch4));
end

% --- A4. PSD: width of a single peak -> q; separation of bimodal peaks -> q
fp_log(LG, 'info', 'A4. PSD sweeps: width/separation -> q (Gaussian carrier) ...');
w_grid = linspace(1, 60, N_sweep);  q_w = nan(size(w_grid));
for k = 1:numel(w_grid)
    Gx = local_psd_unimodal(freq_vec, 40, w_grid(k));
    x  = local_synth_seeded(Gx, freq_vec, fs, N_time, master_seed+200+k);
    [q_w(k), ~, ~] = fp_qgn_periodogram(x, fs);
end
MAPS.psd_w_grid = w_grid; MAPS.psd_q_grid = q_w;
sep_grid = linspace(10, 220, N_sweep); q_sep = nan(size(sep_grid));   % separation up to 220 Hz
for k = 1:numel(sep_grid)
    Gx = fp_psd_bimodal(freq_vec, 8, sep_grid(k), 3);                 % shared primitive, fc1=8
    x  = local_synth_seeded(Gx, freq_vec, fs, N_time, master_seed+300+k);
    [q_sep(k), ~, ~] = fp_qgn_periodogram(x, fs);
end
MAPS.psd_sep_grid = sep_grid; MAPS.psd_qsep_grid = q_sep;
fp_log(LG, 'info', '   peak width: q in [%.2f,%.2f] | peak separation: q in [%.2f,%.2f]', ...
       min(q_w), max(q_w), min(q_sep), max(q_sep));

% --- A5. TWO-DIMENSIONAL MAP q_real(PSD shape, delta) ----------------------
% The ZMNL transform widens the spectrum: the realised q depends NOT only on the
% PSD shape but also on the sinh-arcsinh delta. The map measures q on a grid
% (shape x delta): the generator then inverts the shape at the known delta_eff
% of the row (fp_invert_targets/local_invert_q2d), which removes the systematic
% shift |q_realised - q_target| of the non-Gaussian classes.
fp_log(LG, 'info', 'A5. 2-D map q(shape, delta): unimodal and bimodal PSD ...');
delta2   = cfg.probe.q2d_delta_grid(:)';
rho_grid = linspace(0.025, 1.5, cfg.probe.q2d_rho_n);       % rho=w/fc at fc=40 -> w in [1,60]
sep2     = linspace(10, 220, cfg.probe.q2d_sep_n);                  % separation axis of the bimodal shape
nd = numel(delta2); nr = numel(rho_grid); ns = numel(sep2);
Q_uni = nan(nd, nr); Q_bi = nan(nd, ns);
for d = 1:nd
    for rr = 1:nr
        Gx = local_psd_unimodal(freq_vec, 40, max(rho_grid(rr)*40, 0.5));
        x  = local_synth_seeded(Gx, freq_vec, fs, N_time, master_seed + 400 + (d-1)*nr + rr);
        y  = fp_sas(x, 0.0, delta2(d));
        [Q_uni(d,rr), ~, ~] = fp_qgn_periodogram(y, fs);
    end
    for ss = 1:ns
        Gx = fp_psd_bimodal(freq_vec, 8, sep2(ss), 3);              % shared primitive, fc1=8
        x  = local_synth_seeded(Gx, freq_vec, fs, N_time, master_seed + 700 + (d-1)*ns + ss);
        y  = fp_sas(x, 0.0, delta2(d));
        [Q_bi(d,ss), ~, ~] = fp_qgn_periodogram(y, fs);
    end
end
MAPS.q2d = struct('delta_grid', delta2, 'rho_grid', rho_grid, 'q_uni', Q_uni, ...
                  'sep_grid', sep2, 'q_bi', Q_bi, 'fc_uni', 40, 'fc_bi', 8, 'bimodal_kind', 'fp_psd_bimodal_v33');
% Diagnostics of the widening: shift of q of the narrow peak (rho=min) between
% the Gaussian case (delta=1) and delta=min
[~, i_d1]   = min(abs(delta2 - 1.0));
q_narrow_g  = Q_uni(i_d1, 1);  q_narrow_h = Q_uni(1, 1);
fp_log(LG, 'info', '   rho=%.3f: q(delta=1)=%.3f -> q(delta=%.2f)=%.3f (ZMNL widening +%.3f)', ...
       rho_grid(1), q_narrow_g, delta2(1), q_narrow_h, q_narrow_h - q_narrow_g);

%% =========================================================================
% PART B. ACHIEVABILITY CLOUD (joint constraints, boundaries, gaps)
% A dense Sobol sample over the generator controls of all families gives the
% realised (q, Ku, Sk, CV_RMS). It yields the actual limits of the axes AND
% their joint constraints (for instance the forbidden corner "low q + high Ku").
% =========================================================================
fp_log(LG, 'info', 'B. Achievability cloud (%d configurations, parfor)...', N_cloud);
Sob = sobolset(6, 'Skip', 1e3, 'Leap', 1e2);
Sob = scramble(Sob, 'MatousekAffineOwen');
U = net(Sob, N_cloud);   % [psd_kind, psd_shape, zmnl_delta, zmnl_eps, env_kind, env_depth]

cloud = nan(N_cloud, 5);   % [q, Ku, Sk, CV_RMS, gamma]
parfor i = 1:N_cloud
    seed_i = master_seed + 10000 + i;
    u = U(i,:);
    % (1) PSD: half single-peak, half bimodal; the shape comes from u(2)
    if u(1) < 0.5
        w = 1 + u(2)*59;  Gx = local_psd_unimodal(freq_vec, 40, w);
    else
        sep = 10 + u(2)*210;  Gx = fp_psd_bimodal(freq_vec, 8, sep, 3);   % shared primitive, fc1=8
    end
    x = local_synth_seeded(Gx, freq_vec, fs, N_time, seed_i);
    % (2) ZMNL sinh-arcsinh: delta from u(3) (0.30..2.0), epsilon from u(4) (0..1.2)
    delta = 0.30 + u(3)*1.70;  epsv = (u(4)*1.2);
    xn = fp_sas(x, epsv, delta);
    % (3) Envelope: family from u(5), depth from u(6)
    fk  = min(4, 1 + floor(u(5)*4));
    t_i = (0:N_time-1)'/fs;
    local_set_stream(seed_i + 7);
    A = fp_envelope_family(fk, u(6), t_i, T_total, fs);
    Z = xn .* A;  Z = Z - mean(Z);
    % (4) realised predictors (THE SAME definitions as in the generator)
    [qz, gz, ~] = fp_qgn_periodogram(Z, fs);
    [~, mxk] = max(Gx); f_dom = max(freq_vec(mxk), 0.1);
    Nw = min(max(round(100*fs/f_dom), fs), floor(N_time/4));
    bs = fp_block_stats(Z, Nw, fs, T_total);
    cloud(i,:) = [qz, kurtosis(Z), skewness(Z), bs.CV_RMS, gz];
end

ok = all(isfinite(cloud), 2);
C = cloud(ok, :);
fp_log(LG, 'info', '   valid points of the cloud: %d out of %d', size(C,1), N_cloud);

% --- Limits of the axes and joint constraints ---
ax = {'q','Ku','Sk','CV_RMS','gamma'};
lims = struct();
fp_log(LG, 'info', '=== ACHIEVABLE LIMITS OF THE AXES (5-95%%) ===');
for j = 1:5
    lims.(ax{j}) = [quantile(C(:,j),0.05), quantile(C(:,j),0.95), min(C(:,j)), max(C(:,j))];
    fp_log(LG, 'info', '  %-8s: [%.3f .. %.3f]  (full [%.3f .. %.3f])', ax{j}, lims.(ax{j}));
end
lowq_hiKu = mean(C(:,1) < 0.15 & C(:,2) > 8);
fp_log(LG, 'info', '  Joint: share of points with (q<0.15 AND Ku>8) = %.2f%% (small, so the corner is almost forbidden)', 100*lowq_hiKu);

% --- Volumes of the achievable hull {q,Ku,CV_RMS}: single clip + reference ----
region = struct();
region.ku_clip = KuClip;
% (i) the single clip cfg.clip.Ku is the working metric (used by K3 and by the generator)
Pu = [C(:,1), min(C(:,2), KuClip), C(:,4)];
Pu = Pu(all(isfinite(Pu),2), :);
try
    [~, Vc] = convhulln(Pu);
    region.hull_volume_clip = Vc;
catch ME
    region.hull_volume_clip = NaN;
    fp_log(LG, 'warn', '  the hull (clip %g) was not computed (%s)', KuClip, ME.message);
end
% (ii) the reference clip of 30 gives an additional hull (field hull_volume_raw)
P30 = [C(:,1), min(C(:,2), 30), C(:,4)];
P30 = P30(all(isfinite(P30),2), :);
try
    [~, Vraw] = convhulln(P30);
    region.hull_volume_raw = Vraw;
catch
    region.hull_volume_raw = NaN;
end
fp_log(LG, 'info', '=== COVERAGE (baseline, before the generator) ===');
fp_log(LG, 'info', '  hull volume {q,Ku(clip %g),CV_RMS} = %.4g  [reference clip 30: %.4g]', ...
       KuClip, region.hull_volume_clip, region.hull_volume_raw);
% The internal gap metric is computed on the cloud at the SINGLE clip (normalised coordinates)
lo = min(Pu,[],1); hi = max(Pu,[],1); Pn = (Pu-lo)./max(hi-lo, eps);
try
    ashp = alphaShape(Pn(:,1), Pn(:,2), Pn(:,3));
    ashp.Alpha = 1.5*criticalAlpha(ashp, 'one-region');
    Q = rand(5000,3);
    inQ = inShape(ashp, Q(:,1), Q(:,2), Q(:,3));
    Qin = Q(inQ,:);
    d = pdist2(Qin, Pn, 'euclidean', 'Smallest', 1)';
    region.gap_p95 = quantile(d, 0.95); region.gap_max = max(d);
    fp_log(LG, 'info', '  internal gap (normalised, clip %g): 95%%=%.3f  max=%.3f', ...
           KuClip, region.gap_p95, region.gap_max);
catch ME
    region.gap_p95 = NaN; region.gap_max = NaN;
    fp_log(LG, 'warn', '  the gap was not computed (%s)', ME.message);
end
region.cloud = C; region.axes = ax;
MAPS.region = region;
MAPS.meta = struct('fs', fs, 'T_total', T_total, 'seed', master_seed, 'N_cloud', N_cloud, ...
                   'probe_version', cfg.version.probe, 'ku_clip', KuClip, ...
                   'created', char(datetime('now','Format','yyyy-MM-dd''T''HH:mm:ss')));

maps_file = fullfile(cfg.paths.data, cfg.files.maps);
save(maps_file, 'MAPS');
fp_log(LG, 'info', 'Saved: %s (inversion maps + 2-D map of q + achievability limits).', maps_file);

%% --- Figures (boundaries and calibrations) ---------------------------------
try
    fig1 = figure('Position',[60 60 1300 720], 'Visible', 'off');
    subplot(2,3,1); scatter(C(:,1), min(C(:,2),KuClip), 6, 'filled', 'MarkerFaceAlpha', 0.25);
    xlabel('q'); ylabel(sprintf('Ku (clip %g)', KuClip)); title('Boundary (q,Ku): the forbidden corner is at the upper left'); grid on;
    subplot(2,3,2); scatter(C(:,4), min(C(:,2),KuClip), 6, 'filled', 'MarkerFaceAlpha', 0.25);
    xlabel('CV\_RMS'); ylabel(sprintf('Ku (clip %g)', KuClip)); title('Plane (CV\_RMS, Ku)'); grid on;
    subplot(2,3,3); scatter(C(:,1), C(:,3), 6, 'filled', 'MarkerFaceAlpha', 0.25);
    xlabel('q'); ylabel('Sk'); title('Plane (q, Sk)'); grid on;
    subplot(2,3,4); plot(delta_grid, Ku_sas, '-o', 'LineWidth', 1.5); grid on;
    xlabel('\delta (sinh-arcsinh)'); ylabel('realised Ku'); title('A1: inversion \delta<-Ku');
    subplot(2,3,5); hold on;
    for e = 1:numel(MAPS.env), plot(MAPS.env(e).depth_grid, MAPS.env(e).cv_grid, '-o', 'DisplayName', MAPS.env(e).name); end
    xlabel('envelope depth'); ylabel('CV\_RMS'); title('A3: inversion depth<-CV\_RMS'); legend('Location','nw'); grid on;
    subplot(2,3,6); plot(w_grid, q_w, '-o', sep_grid/10, q_sep, '-s'); grid on;
    xlabel('peak width / (separation/10)'); ylabel('q'); title('A4: inversion PSD shape <- q');
    fp_savefig(cfg, fig1, 'probe_cloud_calibrations', ...
        'Achievability cloud (q,Ku,Sk,CV) and the 1-D calibrations A1/A3/A4', ...
        'achievability_probe.m', ...
        sprintf('hull_clip%g=%.4g; hull_raw30=%.4g; gap_p95=%.3f; gap_max=%.3f; N_cloud_ok=%d', ...
                KuClip, region.hull_volume_clip, region.hull_volume_raw, region.gap_p95, region.gap_max, size(C,1)), ...
        'Achievable region of the predictor space and the inversion calibration maps of the probe');
    close(fig1);
catch ME
    fp_log(LG, 'warn', 'The cloud figure was skipped (%s).', ME.message);
end
try
    fig2 = figure('Position',[60 60 1100 420], 'Visible', 'off');
    cmap = parula(nd);
    subplot(1,2,1); hold on;
    for d = 1:nd, plot(rho_grid, Q_uni(d,:), '-o', 'Color', cmap(d,:), 'DisplayName', sprintf('\\delta=%.2f', delta2(d))); end
    xlabel('\rho = w/f_c (single peak)'); ylabel('realised q'); title('A5: q(\rho, \delta) - unimodal PSD');
    legend('Location', 'southeast', 'NumColumns', 2); grid on;
    subplot(1,2,2); hold on;
    for d = 1:nd, plot(sep2, Q_bi(d,:), '-s', 'Color', cmap(d,:)); end
    xlabel('peak separation, Hz (bimodal)'); ylabel('realised q'); title('A5: q(separation, \delta) - bimodal PSD'); grid on;
    fp_savefig(cfg, fig2, 'probe_q2d_maps', ...
        '2-D maps of the realised q versus the PSD shape and the sinh-arcsinh delta (ZMNL widening of the spectrum)', ...
        'achievability_probe.m', ...
        sprintf('delta_nodes=%d; rho_nodes=%d; sep_nodes=%d; q_shift_narrow=%.3f', nd, nr, ns, q_narrow_h - q_narrow_g), ...
        'Dependence of the realised spectral width q on the PSD shape and on the strength of the ZMNL transform');
    close(fig2);
catch ME
    fp_log(LG, 'warn', 'The 2-D map figure was skipped (%s).', ME.message);
end

%% --- Machine-readable summary and return value -----------------------------
S = struct();
S.version      = cfg.version.probe;
S.seed         = master_seed;
S.fs = fs; S.T_total = T_total; S.N_cloud = N_cloud; S.N_sweep = N_sweep;
S.axis_limits  = lims;
S.lowq_hiKu_share = lowq_hiKu;
S.hull_volume_clip = region.hull_volume_clip;
S.hull_volume_raw30 = region.hull_volume_raw;
S.gap_p95 = region.gap_p95; S.gap_max = region.gap_max;
S.ku_clip = KuClip;
S.q2d = struct('n_delta', nd, 'n_rho', nr, 'n_sep', ns, ...
               'q_shift_narrow_peak', q_narrow_h - q_narrow_g);
S.sweeps = struct('delta_grid', delta_grid, 'Ku_sas', Ku_sas, ...
                  'eps_grid', eps_grid, 'Sk_sas', Sk_sas, ...
                  'w_grid', w_grid, 'q_w', q_w, 'sep_grid', sep_grid, 'q_sep', q_sep);
S.elapsed_s = toc(t_stage);
fp_save_results(cfg, 'probe_summary', S);

R = struct('maps_file', maps_file, 'summary', S);
fp_log(LG, 'info', 'Achievability probe finished in %.1f s.', S.elapsed_s);
fp_log_close(LG);
end

%% =========================================================================
% LOCAL FUNCTIONS (wrappers around the shared lib primitives)
% =========================================================================

% --- Synthesis of a unit-RMS signal from a PSD on a dedicated Threefry substream
function x = local_synth_seeded(Gx, freq, fs, N_time, seed)
    local_set_stream(seed);
    x = fp_synth_from_psd(Gx, freq, fs, N_time, false);
end

% --- Setting of the global random stream (Threefry, as in the generator) -----
function local_set_stream(seed)
    rs = RandStream('Threefry', 'Seed', seed);
    RandStream.setGlobalStream(rs);
end

% --- Single Gaussian peak of width w at fc (narrow band for small w) ---------
function Gx = local_psd_unimodal(freq, fc, w)
    Gx = exp(-((freq-fc)/max(w,1e-6)).^2);
end

% --- Two Gaussian peaks (fc1, fc2), width w, amplitude ratio r=A2/A1 ---------
% The separation of the peaks raises q INDEPENDENTLY of gamma (decoupling of q
% and gamma).
function Gx = local_psd_bimodal(freq, fc1, fc2, w, r) %#ok<DEFNU,INUSD>
% Compatibility wrapper for external scripts: it translates the parametrisation
% (fc1, fc2, w, r) into the shared primitive lib/fp_psd_bimodal (kappa(sep));
% inside the probe fp_psd_bimodal is used directly.
    Gx = fp_psd_bimodal(freq, fc1, max(fc2 - fc1, 1), w);
end
