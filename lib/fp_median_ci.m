function CI = fp_median_ci(pid, vals, B, seed, thr)
% FP_MEDIAN_CI - confidence intervals clustered by ProcessID (95%) for the
% median, the median absolute value and, optionally, the share of values above
% the threshold thr ("unsafe underestimation").
% The independent sampling unit is a process (about 60 correlated rows), so the
% bootstrap resamples PROCESSES with replacement. Used in the main table of the
% method comparison.
    if nargin < 5, thr = []; end
    pid = pid(:); vals = vals(:);
    g = findgroups(pid);
    G = max(g);
    idx_by = accumarray(g, (1:numel(pid))', [], @(v) {v});
    rs = RandStream('Threefry', 'Seed', seed);
    med = nan(B,1); meda = nan(B,1); shr = nan(B,1);
    for bI = 1:B
        gs = randi(rs, G, [G 1]);
        rows = vertcat(idx_by{gs});
        v = vals(rows);
        med(bI)  = median(v);
        meda(bI) = median(abs(v));
        if ~isempty(thr), shr(bI) = mean(v > thr); end
    end
    CI = struct();
    CI.median     = struct('point', median(vals),      'lo', quantile(med, 0.025),  'hi', quantile(med, 0.975));
    CI.median_abs = struct('point', median(abs(vals)), 'lo', quantile(meda, 0.025), 'hi', quantile(meda, 0.975));
    if ~isempty(thr)
        CI.share_gt = struct('thr', thr, 'point', mean(vals > thr), ...
                             'lo', quantile(shr, 0.025), 'hi', quantile(shr, 0.975));
    end
    CI.B = B; CI.n_clusters = G; CI.n_rows = numel(vals);
end
