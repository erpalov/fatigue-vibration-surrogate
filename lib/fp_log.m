function fp_log(LG, level, fmt, varargin)
% FP_LOG - one log line: [ISO][stage][LEVEL] message (file plus console).
% level: 'info' | 'warn' | 'error' | 'debug'.
    if isempty(LG) || ~isstruct(LG), fprintf([fmt '\n'], varargin{:}); return; end
    msg  = sprintf(fmt, varargin{:});
    tstr = char(datetime('now', 'Format', 'yyyy-MM-dd''T''HH:mm:ss'));
    line = sprintf('[%s][%s][%s] %s', tstr, LG.stage, upper(level), msg);
    if isfield(LG, 'fid') && LG.fid > 0, fprintf(LG.fid, '%s\n', line); end
    if ~isfield(LG, 'echo') || LG.echo, fprintf('%s\n', line); end
end
