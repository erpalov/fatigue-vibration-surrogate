function run = fp_run_init(cfg, label)
% FP_RUN_INIT - initialisation of the run context: time stamp, directories.
% Called once per run by the orchestrator; a stage started on its own calls it
% itself. Returns the structure run with the time stamp (which enters the log
% file names) and the version tag (which enters the figure and result file
% names).
    run = struct();
    run.label   = label;
    run.vtag    = cfg.vtag;
    run.ts      = char(datetime('now', 'Format', 'yyyyMMdd_HHmmss'));
    run.started = char(datetime('now', 'Format', 'yyyy-MM-dd''T''HH:mm:ss'));
    dirs = {cfg.paths.logs, cfg.paths.figures, cfg.paths.results};
    for k = 1:numel(dirs)
        if ~exist(dirs{k}, 'dir'), mkdir(dirs{k}); end
    end
end
