function info = fp_env_info()
% FP_ENV_INFO - snapshot of the environment for the logs and the run manifest:
% MATLAB and toolbox versions, host, OS, number of cores and of parpool workers.
    info = struct();
    info.matlab_version = version;
    try, info.matlab_release = version('-release'); catch, info.matlab_release = ''; end
    try
        v = ver;
        info.toolboxes = arrayfun(@(x) sprintf('%s %s', x.Name, x.Version), v, 'UniformOutput', false);
    catch
        info.toolboxes = {};
    end
    host = getenv('COMPUTERNAME');
    if isempty(host), host = getenv('HOSTNAME'); end
    if isempty(host)
        try, host = char(java.net.InetAddress.getLocalHost.getHostName); catch, host = 'unknown'; end
    end
    info.host = host;
    info.os = computer;
    try, info.num_cores = feature('numcores'); catch, info.num_cores = NaN; end
    info.num_workers = 0;
    try
        p = gcp('nocreate');
        if ~isempty(p), info.num_workers = p.NumWorkers; end
    catch
    end
    info.datetime = char(datetime('now', 'Format', 'yyyy-MM-dd''T''HH:mm:ss'));
end
