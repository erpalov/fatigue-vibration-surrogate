function files = fp_save_results(cfg, name, S)
% FP_SAVE_RESULTS - machine-readable copy of the stage results:
% results/<name>_<vtag>.mat (a structure) plus results/<name>_<vtag>.json.
    if ~exist(cfg.paths.results, 'dir'), mkdir(cfg.paths.results); end
    base = fullfile(cfg.paths.results, sprintf('%s_%s', name, cfg.vtag));
    fmat  = [base '.mat'];
    fjson = [base '.json'];
    save(fmat, '-struct', 'S');
    try
        fp_save_json(fjson, S);
    catch ME
        warning('JSON for %s was not written (%s) - the .mat file is available.', name, ME.message);
        fjson = '';
    end
    files = {fmat, fjson};
end
