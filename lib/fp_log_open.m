function LG = fp_log_open(cfg, stage_name)
% FP_LOG_OPEN - open the text log of a stage: logs/<ts>_<stage>.log.
% Line format: [ISO time][stage][LEVEL] message (see fp_log).
    if ~exist(cfg.paths.logs, 'dir'), mkdir(cfg.paths.logs); end
    if isfield(cfg, 'run') && isfield(cfg.run, 'ts'), ts = cfg.run.ts;
    else, ts = char(datetime('now', 'Format', 'yyyyMMdd_HHmmss')); end
    LG = struct();
    LG.stage = stage_name;
    LG.path  = fullfile(cfg.paths.logs, sprintf('%s_%s.log', ts, stage_name));
    LG.fid   = fopen(LG.path, 'a');
    LG.echo  = ~isfield(cfg, 'log') || ~isfield(cfg.log, 'echo') || cfg.log.echo;
    LG.t0    = tic;
    fp_log(LG, 'info', 'log opened: %s', LG.path);
end
