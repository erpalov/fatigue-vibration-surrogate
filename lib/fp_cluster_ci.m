function CI = fp_cluster_ci(pid, ytrue, ypred, B, seed)
% FP_CLUSTER_CI - confidence intervals of metrics clustered by ProcessID.
% The independent sampling unit is a process (about 60 correlated rows), so the
% bootstrap resamples PROCESSES with replacement and recomputes the metrics on
% the pooled rows. Returns point estimates and percentile 95% intervals for R2,
% RMSE, MAE and the median |error|.
    pid = pid(:); ytrue = ytrue(:); ypred = ypred(:);
    g = findgroups(pid);
    G = max(g);
    idx_by = accumarray(g, (1:numel(pid))', [], @(v) {v});
    rs = RandStream('Threefry', 'Seed', seed);
    names = {'R2', 'RMSE', 'MAE', 'MedAE'};
    vals = nan(B, numel(names));
    for bI = 1:B
        gs = randi(rs, G, [G 1]);
        rows = vertcat(idx_by{gs});
        vals(bI, :) = local_metrics(ytrue(rows), ypred(rows));
    end
    pt = local_metrics(ytrue, ypred);
    CI = struct();
    for mI = 1:numel(names)
        CI.(names{mI}) = struct('point', pt(mI), ...
                                'lo', quantile(vals(:, mI), 0.025), ...
                                'hi', quantile(vals(:, mI), 0.975));
    end
    CI.B = B; CI.n_clusters = G; CI.n_rows = numel(pid);
end

function v = local_metrics(yt, yp)
    e = yt - yp;
    v = [1 - sum(e.^2) / sum((yt - mean(yt)).^2), ...
         sqrt(mean(e.^2)), mean(abs(e)), median(abs(e))];
end
