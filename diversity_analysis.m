function R = diversity_analysis(cfg)
%% =========================================================================
% diversity_analysis.m - DIVERSITY CRITERIA OF THE DATASET (K1-K4)
% (stage 6 of the pipeline; called by run_pipeline.m or standalone without an
% argument)
%
% K1 - spread of the residual lambda (Bendat baseline): median, IQR, central
%      95%. A wide distribution of lambda means that the dataset covers the
%      regimes in which the classical methods err.
% K2 - spread of the Miner-equivalent crest factor CF_eq = s_unit/sigma:
%      diversity of the shape of the amplitude distribution.
% K3 - share of the ACTUALLY ACHIEVABLE space covered by the dataset: the volume
%      of the convex hull of the per-process cloud {q, Ku, CV_RMS} of the
%      dataset divided by the volume of the hull of the probe cloud - BOTH with
%      the SAME clip Ku = cfg.clip.Ku. The nominal box cfg.div.K3_legacy_box is
%      only a reference normalisation (the legacy_box fields of the summary).
% K4 - "fan" of lambda versus CV_RMS of the non-stationary branch: median and
%      the q10-q90 corridor over the CV bins, plus the theoretical curve of the
%      underestimation by the stationary theory (m/2)*log10(1+CV^2) (the
%      truncation of the Palmgren-Miner sum when the non-stationarity of the
%      variance is neglected).
%
% OUTPUTS: the stage log, figures (K1/K2 histograms, K3 3-D clouds of the
% generator and of the probe, the K4 fan),
% results/diversity_K4_bins_<vtag>.csv,
% results/diversity_summary_<vtag>.(mat|json).
%% =========================================================================

%% --- Standalone start and initialisation ---------------------------------
if nargin < 1
    addpath(fullfile(fileparts(mfilename('fullpath')), 'lib'));
    cfg = pipeline_config();
    cfg.run = fp_run_init(cfg, 'div_standalone');
end
LG = fp_log_open(cfg, 'stage6_diversity');
t_stage = tic;
KuClip = cfg.clip.Ku;
fp_log(LG, 'info', 'DIVERSITY %s: criteria K1-K4 (single clip Ku=%g)', cfg.version.diversity, KuClip);

D = fp_load_dataset(cfg);
n = numel(D.Target);
fp_log(LG, 'info', 'Data source: %s (%d rows)', D.source, n);
S = struct(); S.version = cfg.version.diversity; S.ku_clip = KuClip;

%% K1. Spread of the residual lambda (Bendat)
[eNB, vNB] = fp_lambda_residuals('NB', D.Target, D.RMS_realized, D.nu0, D.gamma_spec, D.q, D.a, D.b);
lam = eNB(vNB & isfinite(eNB));
S.K1 = struct('median', median(lam), 'q25', quantile(lam,0.25), 'q75', quantile(lam,0.75), ...
              'p2_5', quantile(lam,0.025), 'p97_5', quantile(lam,0.975), ...
              'share_abs_gt_05', mean(abs(lam) > 0.5), 'N', numel(lam));
fp_log(LG, 'info', 'K1 (lambda, decades): median=%+.3f  IQR=[%+.3f..%+.3f]  central 95%%=[%+.3f..%+.3f]  P(|lambda|>0.5)=%.3f', ...
       S.K1.median, S.K1.q25, S.K1.q75, S.K1.p2_5, S.K1.p97_5, S.K1.share_abs_gt_05);

%% K2. Spread of the Miner-equivalent crest factor CF_eq
cf = D.CF_eq(isfinite(D.CF_eq) & D.CF_eq > 0);
S.K2 = struct('median', median(cf), 'p5', quantile(cf,0.05), 'p95', quantile(cf,0.95), 'N', numel(cf));
fp_log(LG, 'info', 'K2 (CF_eq): median=%.3f  5-95%%=[%.3f..%.3f]', S.K2.median, S.K2.p5, S.K2.p95);
try
    fig12 = figure('Position', [60 60 980 400], 'Visible', 'off');
    subplot(1,2,1); histogram(lam, 60); grid on;
    xlabel('log_{10}\lambda (residual to Bendat), decades'); ylabel('rows');
    title(sprintf('K1: spread of \\lambda (central 95%% = %.2f decades)', S.K1.p97_5 - S.K1.p2_5));
    subplot(1,2,2); histogram(cf, 60); grid on;
    xlabel('CF_{eq} = s_{unit}/\sigma'); ylabel('rows');
    title('K2: Miner-equivalent crest factor');
    fp_savefig(cfg, fig12, 'div_K1_K2', ...
        'K1: distribution of the residual lambda; K2: distribution of CF_eq', 'diversity_analysis.m', ...
        sprintf('K1_span95=%.2f; K2_range=[%.2f..%.2f]', S.K1.p97_5-S.K1.p2_5, S.K2.p5, S.K2.p95), ...
        'Diversity of the correction to the narrow-band theory and of the shape of the amplitude distribution');
    close(fig12);
catch ME, fp_log(LG, 'warn', 'Figure K1/K2 skipped (%s).', ME.message);
end

%% K3. Share of the achievable space {q, Ku, CV_RMS} covered by the dataset
% Per-process representatives: (q, Ku) come from the first stationary row of the
% process; CV_RMS comes from the first non-stationary row of the same process.
st = D.Is_Stationary;
[pu_s, ia_s] = unique(D.ProcessID(st));
q_st = D.q(st);  Ku_st = D.Ku(st);
q_rep = q_st(ia_s); Ku_rep = Ku_st(ia_s);
nsm = ~st;
[pu_n, ia_n] = unique(D.ProcessID(nsm));
cv_ns = D.CV_RMS(nsm); cv_rep = cv_ns(ia_n);
[~, iA, iB] = intersect(pu_s, pu_n);
Pgen = [q_rep(iA), min(Ku_rep(iA), KuClip), cv_rep(iB)];
Pgen = Pgen(all(isfinite(Pgen), 2), :);
S.K3 = struct('n_proc', size(Pgen,1), 'ku_clip', KuClip);
try
    [~, Vgen] = convhulln(Pgen);
    S.K3.hull_gen = Vgen;
catch ME
    S.K3.hull_gen = NaN;
    fp_log(LG, 'warn', 'K3: the hull of the dataset was not computed (%s).', ME.message);
end
maps_file = fullfile(cfg.paths.data, cfg.files.maps);
S.K3.hull_probe = NaN; S.K3.K3 = NaN;
if exist(maps_file, 'file')
    Sm = load(maps_file); MAPS = Sm.MAPS;
    if isfield(MAPS, 'region') && isfield(MAPS.region, 'cloud')
        Cp = MAPS.region.cloud;
        Pp = [Cp(:,1), min(Cp(:,2), KuClip), Cp(:,4)];
        Pp = Pp(all(isfinite(Pp), 2), :);
        try
            [~, Vp] = convhulln(Pp);
            S.K3.hull_probe = Vp;
            S.K3.K3 = S.K3.hull_gen / Vp;
        catch, end
    end
else
    fp_log(LG, 'warn', 'K3: %s not found - the normalisation by the achievable region is unavailable (only the nominal legacy_box).', cfg.files.maps);
end
box = cfg.div.K3_legacy_box;
V_box = prod(diff(box, 1, 2));
S.K3.legacy_box = box; S.K3.legacy_box_volume = V_box;
S.K3.share_legacy_box = S.K3.hull_gen / V_box;
fp_log(LG, 'info', 'K3: V_gen(clip %g)=%.4g | V_probe=%.4g | K3 = V_gen/V_probe = %.3f | share of the nominal box (legacy_box) = %.3f (for reference)', ...
       KuClip, S.K3.hull_gen, S.K3.hull_probe, S.K3.K3, S.K3.share_legacy_box);
try
    figK3 = figure('Position', [60 60 640 520], 'Visible', 'off');
    % Both clouds are thinned deterministically to cfg.fig.max_scatter_points
    % (see fp_thin_idx): the hull volumes of K3 are computed ABOVE on the
    % complete data, the cap limits only the drawing. The PDF of this figure is
    % forced to raster by the fp_savefig policy: a 3-D scene with transparency
    % in a vector export kills the MATLAB process (see the header of
    % lib/fp_savefig.m).
    mxp = cfg.fig.max_scatter_points;
    ig = fp_thin_idx(size(Pgen,1), mxp);
    scatter3(Pgen(ig,1), Pgen(ig,2), Pgen(ig,3), 5, [0.1 0.35 0.75], 'filled', 'MarkerFaceAlpha', 0.25); hold on;
    if exist('Pp', 'var') && ~isempty(Pp)
        ip = fp_thin_idx(size(Pp,1), mxp);
        scatter3(Pp(ip,1), Pp(ip,2), Pp(ip,3), 8, [0.85 0.33 0.1], 'MarkerEdgeAlpha', 0.35);
        legend({'dataset (per process)', 'probe cloud'}, 'Location', 'northeast');
    end
    xlabel('q'); ylabel(sprintf('Ku (clip %g)', KuClip)); zlabel('CV\_RMS'); grid on;
    title(sprintf('K3 = %.3f: coverage of the achievable region', S.K3.K3));
    view(40, 22);
    fp_savefig(cfg, figK3, 'div_K3_cloud', ...
        'Per-process cloud of the dataset against the achievability cloud of the probe (same Ku clip)', ...
        'diversity_analysis.m', ...
        sprintf('K3=%.3f; V_gen=%.4g; V_probe=%.4g; clip=%g', S.K3.K3, S.K3.hull_gen, S.K3.hull_probe, KuClip), ...
        'Filling of the actually achievable predictor space by the dataset');
    close(figK3);
catch ME, fp_log(LG, 'warn', 'Figure K3 skipped (%s).', ME.message);
end

%% K4. "Fan" of lambda versus CV_RMS of the non-stationary branch plus the theory
mask4 = nsm & vNB & isfinite(eNB) & isfinite(D.CV_RMS);
cv4 = D.CV_RMS(mask4); lam4 = eNB(mask4);
m_sn4 = -1 ./ D.b(mask4);
theo4 = (m_sn4/2) .* log10(1 + cv4.^2);   % underestimation when the non-stationary variance is ignored
nbins = cfg.div.K4_nbins;
edges = linspace(0, quantile(cv4, 0.995), nbins+1);
bin = discretize(cv4, edges);
rows = cell(nbins, 1);
for k = 1:nbins
    mk = (bin == k);
    if any(mk)
        rows{k} = [0.5*(edges(k)+edges(k+1)), sum(mk), median(lam4(mk)), ...
                   quantile(lam4(mk), 0.10), quantile(lam4(mk), 0.90), median(theo4(mk))];
    else
        rows{k} = [0.5*(edges(k)+edges(k+1)), 0, NaN, NaN, NaN, NaN];
    end
end
K4 = vertcat(rows{:});
Tk4 = array2table(K4, 'VariableNames', {'CV_center','N','median_lambda','q10','q90','median_theory'});
writetable(Tk4, local_res_csv(cfg, 'diversity_K4_bins'));
S.K4 = struct('nbins', nbins, 'cv_max_used', edges(end), ...
              'median_lambda_top_bin', K4(end,3), 'median_theory_top_bin', K4(end,6));
fp_log(LG, 'info', 'K4: top bin CV=%.2f: median lambda=%.3f decades (theory (m/2)log10(1+CV^2)=%.3f decades)', ...
       K4(end,1), K4(end,3), K4(end,6));
try
    figK4 = figure('Position', [60 60 760 460], 'Visible', 'off');
    ok4 = K4(:,2) > 0;
    xc = K4(ok4,1);
    fill([xc; flipud(xc)], [K4(ok4,4); flipud(K4(ok4,5))], [0.3 0.5 0.9], ...
         'FaceAlpha', 0.25, 'EdgeColor', 'none'); hold on;
    plot(xc, K4(ok4,3), '-o', 'LineWidth', 1.6, 'Color', [0.1 0.3 0.7]);
    plot(xc, K4(ok4,6), 'r--', 'LineWidth', 1.4);
    grid on; xlabel('CV_{RMS} of the non-stationary branch'); ylabel('log_{10}\lambda, decades');
    legend({'q10-q90', 'median \lambda', 'theory (m/2)\cdotlog_{10}(1+CV^2)'}, 'Location', 'northwest');
    title('K4: growth of the correction \lambda with the non-stationarity of the variance');
    fp_savefig(cfg, figK4, 'div_K4_fan', ...
        'Fan of the residual lambda versus CV_RMS with the theoretical underestimation curve', 'diversity_analysis.m', ...
        sprintf('lambda_top=%.3f; theory_top=%.3f; nbins=%d', K4(end,3), K4(end,6), nbins), ...
        'Monotone growth of the correction to the stationary theory with the non-stationarity of the variance');
    close(figK4);
catch ME, fp_log(LG, 'warn', 'Figure K4 skipped (%s).', ME.message);
end

%% Machine-readable summary and return value
S.elapsed_s = toc(t_stage);
fp_save_results(cfg, 'diversity_summary', S);
R = struct('summary', S);
fp_log(LG, 'info', 'Diversity analysis finished in %.1f s.', S.elapsed_s);
fp_log_close(LG);
end

%% --- Path of the result table of the stage ----------------------------------
function p = local_res_csv(cfg, nm)
    if ~exist(cfg.paths.results, 'dir'), mkdir(cfg.paths.results); end
    p = fullfile(cfg.paths.results, sprintf('%s_%s.csv', nm, cfg.vtag));
end
