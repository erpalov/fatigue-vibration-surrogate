function [idx_tr, idx_va, idx_te, pids_tr, pids_va, pids_te] = fp_make_split( ...
        ProcessIDs, unique_pids, pid_class, pid_Su, pid_a, split_mode, seed, ho_dir)
% FP_MAKE_SPLIT - construction of the train/val/test split for a given mode.
% SHARED by the perceptron stage and by the method comparison: it guarantees
% that the "network on the test set" column of the main table is evaluated on
% exactly the same group split (seed = 42).
% All modes are group-disjoint by ProcessID. holdout_*: the test set is the
% upper (or lower, ho_dir) quartile of a per-process variable; train/val are the
% remaining three quartiles (stratified by class). Su and a are constant within
% a process.
    if nargin < 8, ho_dir = 'top'; end
    rng(seed, 'twister');
    switch split_mode
        case 'group_stratified'
            c1 = cvpartition(pid_class, 'HoldOut', 0.30);
            tr_mask = training(c1);
            rem_pids  = unique_pids(~tr_mask); rem_strat = pid_class(~tr_mask);
            c2 = cvpartition(rem_strat, 'HoldOut', 0.50);
            pids_tr = unique_pids(tr_mask);
            pids_va = rem_pids(training(c2));
            pids_te = rem_pids(test(c2));
        case {'holdout_Su_quartile', 'holdout_a_quartile'}
            if strcmp(split_mode, 'holdout_Su_quartile'), v = pid_Su; else, v = pid_a; end
            qv = quantile(v, [0.25 0.75]);
            if strcmp(ho_dir, 'top')
                te_sel = v >= qv(2);            % upper quartile -> test (extrapolation upwards)
            else
                te_sel = v <= qv(1);            % lower quartile -> test (extrapolation downwards)
            end
            pids_te = unique_pids(te_sel);
            rem_pids  = unique_pids(~te_sel); rem_strat = pid_class(~te_sel);
            % out of the remaining 3 quartiles: about 82% train / 18% val
            % (which gives about 70/15/15 of the whole set)
            c2 = cvpartition(rem_strat, 'HoldOut', 0.1765);
            pids_tr = rem_pids(training(c2));
            pids_va = rem_pids(test(c2));
        otherwise
            error('Unknown split_mode: %s', split_mode);
    end
    idx_tr = find(ismember(ProcessIDs, pids_tr));
    idx_va = find(ismember(ProcessIDs, pids_va));
    idx_te = find(ismember(ProcessIDs, pids_te));
end
