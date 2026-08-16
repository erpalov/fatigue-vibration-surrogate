function CI = fp_paired_cluster_ci(pid, err1, err2, B, seed)
% FP_PAIRED_CLUSTER_CI - PAIRED cluster bootstrap (by ProcessID) of the
% difference of the errors of two methods evaluated on THE SAME rows [MAJOR].
%
% The differences between methods are an order of magnitude smaller than the
% spread between processes, so unpaired intervals (fp_median_ci applied to each
% method separately) overlap even when one method is systematically better. The
% paired statistic removes the between-process variance: the row-wise
% differences
%   d_abs = |err1| - |err2|   (>0 means method 2 is MORE accurate in modulus),
%   d_sgn =  err1  -  err2    (signed shift)
% are formed and PROCESSES are resampled with replacement (the independent
% sampling unit is a process; the Threefry(seed) stream is the same as in
% fp_cluster_ci/fp_median_ci).
%
% INPUT:  pid, err1, err2 - vectors of equal length (errors in decades on the
%         common rows); B - number of replications; seed - bootstrap seed.
% OUTPUT: CI.dabs / CI.dsgn - struct(point, lo, hi) for the median difference;
%         CI.p_dabs_gt0 / CI.p_dsgn_gt0 - struct(point, lo, hi) for the share of
%         rows with d>0;
%         CI.n_rows, CI.n_clusters, CI.B.
    pid = pid(:); err1 = err1(:); err2 = err2(:);
    assert(numel(pid) == numel(err1) && numel(err1) == numel(err2), ...
        'fp_paired_cluster_ci: lengths of pid/err1/err2 differ.');
    fin = isfinite(err1) & isfinite(err2) & isfinite(pid);
    pid = pid(fin); err1 = err1(fin); err2 = err2(fin);
    d_abs = abs(err1) - abs(err2);
    d_sgn = err1 - err2;

    CI = struct('dabs', struct('point', NaN, 'lo', NaN, 'hi', NaN), ...
                'p_dabs_gt0', struct('point', NaN, 'lo', NaN, 'hi', NaN), ...
                'dsgn', struct('point', NaN, 'lo', NaN, 'hi', NaN), ...
                'p_dsgn_gt0', struct('point', NaN, 'lo', NaN, 'hi', NaN), ...
                'n_rows', numel(d_abs), 'n_clusters', 0, 'B', B);
    if isempty(d_abs), return; end

    g = findgroups(pid);
    G = max(g);
    CI.n_clusters = G;
    idx_by = accumarray(g, (1:numel(pid))', [], @(v) {v});

    CI.dabs.point       = median(d_abs);
    CI.p_dabs_gt0.point = mean(d_abs > 0);
    CI.dsgn.point       = median(d_sgn);
    CI.p_dsgn_gt0.point = mean(d_sgn > 0);
    if G < 2, return; end

    rs = RandStream('Threefry', 'Seed', seed);
    vals = nan(B, 4);
    for bI = 1:B
        gs = randi(rs, G, [G 1]);
        rows = vertcat(idx_by{gs});
        vals(bI, :) = [median(d_abs(rows)), mean(d_abs(rows) > 0), ...
                       median(d_sgn(rows)), mean(d_sgn(rows) > 0)];
    end
    qs = quantile(vals, [0.025 0.975], 1);
    CI.dabs.lo       = qs(1,1); CI.dabs.hi       = qs(2,1);
    CI.p_dabs_gt0.lo = qs(1,2); CI.p_dabs_gt0.hi = qs(2,2);
    CI.dsgn.lo       = qs(1,3); CI.dsgn.hi       = qs(2,3);
    CI.p_dsgn_gt0.lo = qs(1,4); CI.p_dsgn_gt0.hi = qs(2,4);
end
