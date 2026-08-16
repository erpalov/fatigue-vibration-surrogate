function fp_log_close(LG)
% FP_LOG_CLOSE - final line with the elapsed time and closing of the log file.
    if isempty(LG) || ~isstruct(LG), return; end
    try
        fp_log(LG, 'info', 'log closed; stage duration %.1f s', toc(LG.t0));
    catch
    end
    if isfield(LG, 'fid') && LG.fid > 0, fclose(LG.fid); end
end
