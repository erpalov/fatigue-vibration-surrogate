%% =========================================================================
% run_pipeline.m - ORCHESTRATOR OF THE PIPELINE (fatigue dataset + surrogate)
%
% RUNS THE SELECTED STAGES IN ORDER with a check of the input artefacts, error
% trapping, timings and the writing of a RUN MANIFEST:
%   1. achievability_probe  - achievability probe (inversion maps + 2-D map of q)
%   2. gen_stat_nonstat     - dataset generator (41-column table)
%   3. hparam_bayesopt      - Bayesian optimisation of the hyperparameters
%   4. perceptr             - training of the targets and networks (ablations, ensemble)
%   5. methods_comparison   - table comparing the methods
%   6. diversity_analysis   - diversity criteria K1-K4
%   7. validation_field     - FIELD VALIDATION on strain-gauge records
%
% CONFIGURATION. The only source of parameters is pipeline_config.m. This header
% sets ONLY the list of stages, the run label and pointwise overrides of the
% configuration (cfg_overrides) for a particular run, so that the base
% configuration remains the reference. Every stage also runs STANDALONE (without
% arguments): it then calls pipeline_config() itself.
%
% RUN ARTEFACTS: logs/<ts>_<stage>.log; figures/*.png + *.pdf +
% figures_index.csv; results/*.csv|mat|json; results/run_manifest_<ts>.json
% (environment, seeds, versions, stage statuses/timings, md5 of the file
% artefacts, full snapshot of the configuration) plus the stable copy
% results/run_manifest.json.
%% =========================================================================
clearvars; clc; close all;

%% ======================= RUN SETTINGS =====================================
% Stage 7 is part of the chain: in an end-to-end run 1->7 the networks are
% trained on the current dataset by the time it starts. The strain-gauge files
% are checked by stage 7 ITSELF: their absence gives the status skipped and does
% not break the run.
% BEFORE a full run a smoke run is mandatory: N_samples=2000, densify=false
% (examples of overrides below).
stages_to_run = 1:7;        % which stages to execute (by number, in ascending order)
run_label     = 'full';     % run label (goes into the manifest)
cfg_overrides = struct();   % pointwise overrides of pipeline_config()
% Examples (uncomment when needed):
% cfg_overrides.gen.N_samples   = 2000;    % fast smoke run of the generator
% cfg_overrides.gen.densify     = false;
% cfg_overrides.perc.run_holdout = false;  % without the 8 hold-out trainings
% cfg_overrides.bayes.max_evals = 10;
%% ==========================================================================

addpath(fullfile(fileparts(mfilename('fullpath')), 'lib'));
cfg = pipeline_config();
cfg = local_apply_overrides(cfg, cfg_overrides);
cfg.run = fp_run_init(cfg, run_label);
LG = fp_log_open(cfg, 'pipeline');
run_started = datetime('now');

fp_log(LG, 'info', 'PIPELINE %s, run "%s" (tag %s, time stamp %s)', ...
       cfg.version.pipeline, run_label, cfg.vtag, cfg.run.ts);
fp_log(LG, 'info', 'Stages to execute: %s', mat2str(stages_to_run));
if ~isempty(fieldnames(cfg_overrides))
    fp_log(LG, 'warn', 'Configuration overrides are active: %s', jsonencode(cfg_overrides));
end

%% --- Environment and required toolboxes -------------------------------------
env = fp_env_info();
fp_log(LG, 'info', 'Environment: %s', jsonencode(env));
need_tb = {'Statistics and Machine Learning Toolbox', 'Signal Processing Toolbox', ...
           'Deep Learning Toolbox', 'Parallel Computing Toolbox'};
vv = ver; have_tb = {vv.Name};
for k = 1:numel(need_tb)
    if ~ismember(need_tb{k}, have_tb)
        fp_log(LG, 'warn', 'TOOLBOX NOT FOUND: %s - the corresponding stages may fail.', need_tb{k});
    end
end
try
    pp = gcp('nocreate');
    if isempty(pp), pp = parpool; end
    fp_log(LG, 'info', 'Parallel pool: %d workers.', pp.NumWorkers);
catch ME
    fp_log(LG, 'warn', 'Parallel pool not started (%s) - parfor will run serially.', ME.message);
end

%% --- Stage registry: function, hard/soft dependencies, products -------------
ST = repmat(struct('num',[], 'name','', 'fun',[], 'hard',{{}}, 'soft',{{}}, 'produces',{{}}), 7, 1);
ST(1).num=1; ST(1).name='Achievability probe';
ST(1).fun=@achievability_probe;
ST(1).hard={}; ST(1).soft={}; ST(1).produces={cfg.files.maps};
ST(2).num=2; ST(2).name='Dataset generator';
ST(2).fun=@gen_stat_nonstat;
ST(2).hard={}; ST(2).soft={cfg.files.maps}; ST(2).produces={cfg.files.dataset, cfg.files.meta};
ST(3).num=3; ST(3).name='Bayesian optimisation';
ST(3).fun=@hparam_bayesopt;
ST(3).hard={cfg.files.dataset}; ST(3).soft={}; ST(3).produces={cfg.files.best_hparams, cfg.files.bayes_result};
ST(4).num=4; ST(4).name='Perceptron (targets + networks)';
ST(4).fun=@perceptr;
ST(4).hard={cfg.files.dataset, cfg.files.meta}; ST(4).soft={cfg.files.best_hparams};
ST(4).produces={cfg.files.net_DT, cfg.files.net_lambda, cfg.files.net_lambdaTB, ...
                cfg.files.net_lambdaTB_nonu0, cfg.files.model_metrics};
ST(5).num=5; ST(5).name='Method comparison';
ST(5).fun=@methods_comparison;
ST(5).hard={cfg.files.dataset, cfg.files.meta, cfg.files.net_DT};
ST(5).soft={cfg.files.net_lambdaTB, cfg.files.net_lambdaTB_nonu0};
ST(5).produces={};
ST(6).num=6; ST(6).name='Diversity criteria';
ST(6).fun=@diversity_analysis;
ST(6).hard={cfg.files.dataset, cfg.files.meta}; ST(6).soft={cfg.files.maps};
ST(6).produces={};
ST(7).num=7; ST(7).name='Field validation (strain gauges)';
ST(7).fun=@validation_field;
% The strain-gauge data are checked INSIDE the stage (absent -> skipped, the run
% does not fail); IMPORTANT: run it on networks trained on the CURRENT dataset
% (see cfg.valid).
ST(7).hard={cfg.files.net_lambdaTB};
ST(7).soft={cfg.files.net_DT, cfg.files.net_lambdaTB_nonu0};
ST(7).produces={};

%% --- Execution of the stages -------------------------------------------------
stage_status = repmat(struct('num',[], 'name','', 'status','not_requested', 'seconds',0, 'error',''), 7, 1);
for s = 1:7, stage_status(s).num = s; stage_status(s).name = ST(s).name; end

for s = sort(stages_to_run(:)')
    st = ST(s);
    % --- hard dependencies: without them the stage is skipped ---
    missing = {};
    for d = 1:numel(st.hard)
        f = fullfile(cfg.paths.data, st.hard{d});
        if ~exist(f, 'file')
            missing{end+1} = st.hard{d}; %#ok<SAGROW>
        else
            di = dir(f);
            if datetime(di.datenum, 'ConvertFrom', 'datenum') < run_started
                fp_log(LG, 'warn', 'Stage %d: artefact %s was created BEFORE this run (%s) - used as is.', ...
                       s, st.hard{d}, datestr(di.datenum, 'yyyy-mm-dd HH:MM'));
            end
        end
    end
    if ~isempty(missing)
        stage_status(s).status = 'skipped_deps';
        stage_status(s).error  = sprintf('required artefacts are missing: %s', strjoin(missing, ', '));
        fp_log(LG, 'error', 'STAGE %d (%s) SKIPPED: %s', s, st.name, stage_status(s).error);
        continue;
    end
    % --- soft dependencies: a warning only (the stage has a fallback) ---
    for d = 1:numel(st.soft)
        f = fullfile(cfg.paths.data, st.soft{d});
        if ~exist(f, 'file')
            fp_log(LG, 'warn', 'Stage %d: the recommended artefact %s is missing - the stage uses its fallback.', s, st.soft{d});
        end
    end
    fp_log(LG, 'info', '================ STAGE %d: %s ================', s, st.name);
    t0 = tic;
    try
        st.fun(cfg);
        stage_status(s).status = 'ok';
    catch ME
        stage_status(s).status = 'failed';
        stage_status(s).error  = ME.message;
        fp_log(LG, 'error', 'STAGE %d (%s) FAILED: %s', s, st.name, ME.message);
        try
            fp_log(LG, 'error', '%s', getReport(ME, 'extended', 'hyperlinks', 'off'));
        catch
        end
    end
    stage_status(s).seconds = toc(t0);
    fp_log(LG, 'info', 'Stage %d: status=%s, %.1f s.', s, stage_status(s).status, stage_status(s).seconds);
end

%% --- Run manifest ------------------------------------------------------------
man = struct();
man.run = struct('label', run_label, 'ts', cfg.run.ts, 'started', cfg.run.started, ...
                 'finished', char(datetime('now', 'Format', 'yyyy-MM-dd''T''HH:mm:ss')), ...
                 'vtag', cfg.vtag, 'pipeline_version', cfg.version.pipeline, ...
                 'stages_requested', stages_to_run);
man.env      = env;
man.seeds    = cfg.seeds;
man.versions = cfg.version;
man.stages   = stage_status;
man.artifacts = local_artifact_info(cfg);
man.cfg      = cfg;
man_json_ts = fullfile(cfg.paths.results, sprintf('run_manifest_%s.json', cfg.run.ts));
fp_save_json(man_json_ts, man);
fp_save_json(fullfile(cfg.paths.results, 'run_manifest.json'), man);
save(fullfile(cfg.paths.results, sprintf('run_manifest_%s.mat', cfg.run.ts)), '-struct', 'man');
fp_log(LG, 'info', 'Run manifest: %s (plus the stable copy run_manifest.json)', man_json_ts);

fp_log(LG, 'info', '==================== RUN SUMMARY ====================');
for s = sort(stages_to_run(:)')
    fp_log(LG, 'info', '  Stage %d %-26s %-13s %8.1f s  %s', s, stage_status(s).name, ...
           stage_status(s).status, stage_status(s).seconds, stage_status(s).error);
end
fp_log_close(LG);

%% =========================================================================
% LOCAL FUNCTIONS OF THE ORCHESTRATOR
% =========================================================================

% --- Recursive application of the overrides to the base configuration --------
function cfg = local_apply_overrides(cfg, ov)
    fn = fieldnames(ov);
    for k = 1:numel(fn)
        if isstruct(ov.(fn{k})) && isfield(cfg, fn{k}) && isstruct(cfg.(fn{k}))
            cfg.(fn{k}) = local_apply_overrides(cfg.(fn{k}), ov.(fn{k}));
        else
            cfg.(fn{k}) = ov.(fn{k});
        end
    end
end

% --- Passport of the file artefacts: presence, size, time, md5 ---------------
function A = local_artifact_info(cfg)
    names = fieldnames(cfg.files);
    A = struct();
    for k = 1:numel(names)
        f = fullfile(cfg.paths.data, cfg.files.(names{k}));
        info = struct('file', cfg.files.(names{k}), 'exists', exist(f, 'file') == 2, ...
                      'bytes', 0, 'mtime', '', 'md5', '');
        if info.exists
            di = dir(f);
            info.bytes = di.bytes;
            info.mtime = char(datetime(di.datenum, 'ConvertFrom', 'datenum', ...
                                       'Format', 'yyyy-MM-dd''T''HH:mm:ss'));
            try, info.md5 = fp_file_md5(f); catch, info.md5 = ''; end
        end
        A.(names{k}) = info;
    end
end
