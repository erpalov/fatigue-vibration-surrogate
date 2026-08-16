function R = hparam_bayesopt(cfg)
%% =========================================================================
% hparam_bayesopt.m - BAYESIAN OPTIMISATION OF THE HYPERPARAMETERS
% (stage 3 of the pipeline; called by run_pipeline.m or standalone without an
% argument)
%
% DATA ISOLATION CONTOUR [CRITICAL]:
%   * Refitting of the best configuration: the early stopping and the selection
%     of the weights ('best-validation') use the VALIDATION set of the final
%     split; the test set takes part ONLY in the final predict (otherwise there
%     would be an optimistic leak into r2B and into the confidence intervals).
%     r2_val is stored, the isolation of the test set is logged and the
%     disjointness of the validation and test sets is asserted.
%   * The subsample used for the hyperparameter search is built ONLY from the
%     train processes of the final split (the class proportions are taken from
%     train); letting test rows influence the choice of hyperparameters would be
%     a leak at the model selection level. Asserts: the intersections of the
%     subsample with the final test and validation sets are empty.
%
% Two variants (cfg.bayes.variant):
%   'A' (minimum code): fitrnet + 'OptimizeHyperparameters' (the built-in
%       bayesopt over LayerSizes, Activations, Lambda(L2)). fitrnet uses
%       full-batch L-BFGS and does NOT optimise dropout/LR/batch size - those
%       fields of best_hparams are filled with the perceptron defaults.
%   'B' (recommended): a manual bayesopt over optimizableVariable (depth, width,
%       dropout, LR, L2, batch size) applied to THE SAME architecture as the
%       perceptron uses (trainNetwork); the objective is the validation RMSE of
%       the residual lambda (Bendat baseline).
% Both work on a STRATIFIED SUBSAMPLE of processes that preserves the group
% partitioning; the best configuration is then refitted on the FULL train set
% (group split by fp_make_split with cfg.seeds.split - the same one used by the
% perceptron and by the method comparison).
%
% OUTPUTS: best_hparams.mat (hp: depth,width,dropout,lr,L2,minibatch),
% bayesopt_B_result.mat (best point, metrics, normalisation), the stage log,
% results/bayesopt_trace_<vtag>.csv (the complete search trace: points plus the
% objective), results/bayesopt_summary_<vtag>.(mat|json).
%
% WORKFLOW: stage 3 -> best_hparams.mat -> stage 4 (perceptr.m).
% Requires the Statistics and Machine Learning Toolbox and the Deep Learning
% Toolbox.
%% =========================================================================

%% --- Standalone start and initialisation ---------------------------------
if nargin < 1
    addpath(fullfile(fileparts(mfilename('fullpath')), 'lib'));
    cfg = pipeline_config();
    cfg.run = fp_run_init(cfg, 'bayes_standalone');
end
LG = fp_log_open(cfg, 'stage3_bayesopt');
t_stage = tic;

VARIANT          = cfg.bayes.variant;
n_proc_subsample = cfg.bayes.n_proc_subsample;
bo_max_evals     = cfg.bayes.max_evals;
net_seed         = cfg.seeds.net;      % seed of the weight/batch initialisation (as in the perceptron)

fp_log(LG, 'info', 'BAYESOPT %s: variant %s, subsample of %d processes, budget of %d iterations', ...
       cfg.version.bayesopt, VARIANT, n_proc_subsample, bo_max_evals);

%% --- Loading (minimal; lambda comes from the shared lib function) ----------
data_name = fullfile(cfg.paths.data, cfg.files.dataset);
if ~exist(data_name, 'file'), error('%s not found - run the generator first (stage 2).', data_name); end
T  = parquetread(data_name);
X  = [T.Su, T.a, T.b, T.RMS_realized, T.q, T.nu0, ...
      T.Sk, T.Ku, T.CV_RMS, T.I_max, T.CV_v0, T.E_TC];
[Ylam, lam_ok] = fp_lambda_residuals('NB', T.Target_log_D_T, T.RMS_realized, T.nu0, ...
                                     T.gamma_spec, T.q, T.a, T.b);
ProcessID = T.ProcessID; ClassCode = T.ClassCode; IsFloor = logical(T.is_floored);
ok = lam_ok & ~IsFloor;
fp_log(LG, 'info', 'Rows loaded: %d; valid for lambda (floored excluded): %d', height(T), sum(ok));

%% --- FINAL group split - BEFORE the subsampling [MAJOR] --------------------
% The split by ProcessID uses the single function fp_make_split
% (cfg.seeds.split), so train/val/test are the same as in the perceptron (stage
% 4) and in the method comparison (stage 5).
[upids, ia] = unique(ProcessID); pid_cls = ClassCode(ia);
pid_Su = T.Su(ia); pid_a = T.a(ia);
[idx_tr_f, idx_va_f, idx_te_f, pids_tr_f, pids_va_f, pids_te_f] = fp_make_split( ...
    ProcessID, upids, pid_cls, pid_Su, pid_a, 'group_stratified', cfg.seeds.split);
fp_log(LG, 'info', 'Final split (shared with stages 4/5): train/val/test processes = %d / %d / %d', ...
       numel(pids_tr_f), numel(pids_va_f), numel(pids_te_f));

%% --- Stratified subsample taken ONLY from the TRAIN processes --------------
% The class proportions come from the train processes; the final val/test sets
% never enter the hyperparameter search (asserts below).
cls_tr_f = pid_cls(ismember(upids, pids_tr_f));   % the sorted-unique order is consistent
rng(cfg.bayes.subsample_seed, 'twister');
sel_pids = [];
for cc = 1:4
    pc = pids_tr_f(cls_tr_f==cc);
    take = round(n_proc_subsample * mean(cls_tr_f==cc));
    take = min(take, numel(pc));
    sel_pids = [sel_pids; pc(randperm(numel(pc), take))]; %#ok<AGROW>
end
assert(isempty(intersect(sel_pids, pids_te_f)), ...
    'The search subsample intersects the final TEST set - the isolation is violated.');
assert(isempty(intersect(sel_pids, pids_va_f)), ...
    'The search subsample intersects the final VALIDATION set - the isolation is violated.');
fp_log(LG, 'info', 'Search subsample: %d processes, all from train; intersections with the final test/val: 0/0 (assert).', ...
       numel(sel_pids));
in_sub = ismember(ProcessID, sel_pids) & ok;
% group train/val INSIDE the subsample (for the search); the class of a process
% comes from the already built correspondence (upids, ia): the sorted-unique
% order is identical
sub_pids = unique(ProcessID(in_sub));
sub_cls  = pid_cls(ismember(upids, sub_pids));
cvp = cvpartition(sub_cls, 'HoldOut', 0.25);
pids_tr = sub_pids(training(cvp)); pids_va = sub_pids(test(cvp));
itr = find(in_sub & ismember(ProcessID, pids_tr));
iva = find(in_sub & ismember(ProcessID, pids_va));
fp_log(LG, 'info', 'Subsample: %d processes, train/val rows = %d / %d', numel(sub_pids), numel(itr), numel(iva));

% normalisation mu/sigma over the train part of the subsample
muX = mean(X(itr,:),1); sgX = std(X(itr,:),0,1); sgX(sgX==0)=1;
Ztr = (X(itr,:)-muX)./sgX; Ytr = Ylam(itr);
Zva = (X(iva,:)-muX)./sgX; Yva = Ylam(iva);

S = struct(); S.version = cfg.version.bayesopt; S.variant = VARIANT;
S.n_proc_subsample = numel(sub_pids); S.rows_tr = numel(itr); S.rows_va = numel(iva);

%% =======================  VARIANT A: fitrnet auto  ========================
if strcmpi(VARIANT, 'A')
    fp_log(LG, 'info', '=== Variant A: fitrnet + OptimizeHyperparameters (bayesopt) ===');
    Mdl = fitrnet(Ztr, Ytr, ...
        'OptimizeHyperparameters', {'LayerSizes','Activations','Lambda','LayerWeightsInitializer'}, ...
        'HyperparameterOptimizationOptions', ...
            struct('Optimizer','bayesopt','MaxObjectiveEvaluations',bo_max_evals, ...
                   'AcquisitionFunctionName','expected-improvement-plus', ...
                   'ShowPlots',false,'Verbose',1,'KFold',5));
    yhat = predict(Mdl, Zva);
    r2 = 1 - sum((Yva-yhat).^2)/sum((Yva-mean(Yva)).^2);
    fp_log(LG, 'info', 'Variant A: val R2(lambda) on the group validation set = %.4f', r2);
    save(fullfile(cfg.paths.data, 'bayesopt_A_result.mat'), 'Mdl', 'muX', 'sgX', 'r2');
    % --- Single best_hparams.mat for the perceptron ---
    % fitrnet selects LayerSizes (a vector of widths) and Lambda (=L2). The
    % perceptron uses a uniform width: depth = number of layers, width = mean
    % width; fitrnet does not optimise dropout/LR/batch, so the perceptron
    % defaults are used for them.
    Ls = Mdl.LayerSizes;
    depthA = max(numel(Ls), 1);
    widthA = max(round(mean(Ls)), 1);
    try, lamA = Mdl.ModelParameters.Lambda; catch, lamA = cfg.perc.arch_L2; end
    hp = struct('depth', depthA, 'width', widthA, 'dropout', cfg.perc.arch_dropout, ...
                'lr', cfg.perc.arch_lr, 'L2', lamA, 'minibatch', cfg.perc.arch_minibatch);
    save(fullfile(cfg.paths.data, cfg.files.best_hparams), 'hp');
    fp_log(LG, 'info', ['best_hparams.mat written (variant A): depth=%d width=%d L2=%.1e; ' ...
                        'dropout/LR/batch keep their defaults (fitrnet does not optimise them).'], ...
           hp.depth, hp.width, hp.L2);
    S.val_r2 = r2; S.hp = hp;
end

%% ===================  VARIANT B: manual bayesopt  =========================
if strcmpi(VARIANT, 'B')
    fp_log(LG, 'info', '=== Variant B: manual bayesopt over the perceptron architecture (6 axes) ===');
    vars = [
        optimizableVariable('depth',   [1 4],           'Type','integer')
        optimizableVariable('width',   [32 256],        'Type','integer','Transform','log')
        optimizableVariable('dropout', [0 0.30])
        optimizableVariable('lr',      [1e-4 1e-2],     'Transform','log')
        optimizableVariable('L2',      [1e-6 1e-2],     'Transform','log')
        optimizableVariable('mbatch',  [256 1024],      'Type','integer','Transform','log') ];
    obj = @(p) local_objective(p, Ztr, Ytr, Zva, Yva, net_seed);
    res = bayesopt(obj, vars, ...
        'MaxObjectiveEvaluations', bo_max_evals, ...
        'AcquisitionFunctionName', 'expected-improvement-plus', ...
        'IsObjectiveDeterministic', false, ...
        'PlotFcn', [], 'Verbose', 1);
    bp = bestPoint(res);
    fp_log(LG, 'info', 'BEST configuration (bayesopt): depth=%d width=%d dropout=%.3f LR=%.1e L2=%.1e mbatch=%d', ...
           bp.depth, bp.width, bp.dropout, bp.lr, bp.L2, bp.mbatch);

    % --- Complete search trace: points plus the objective --------------------
    try
        Ttrace = res.XTrace;
        Ttrace.Objective = res.ObjectiveTrace;
        Ttrace.iteration = (1:height(Ttrace))';
        trace_csv = fullfile(cfg.paths.results, sprintf('bayesopt_trace_%s.csv', cfg.vtag));
        if ~exist(cfg.paths.results, 'dir'), mkdir(cfg.paths.results); end
        writetable(Ttrace, trace_csv);
        fp_log(LG, 'info', 'bayesopt trace (%d points) -> %s', height(Ttrace), trace_csv);
    catch ME
        fp_log(LG, 'warn', 'The bayesopt trace was not written (%s).', ME.message);
    end

    % --- REFITTING of the best configuration on the FULL train + honest test -
    % [CRITICAL] The early stopping and the weight selection ('best-validation')
    % use the VALIDATION set of the final split (idx_va_f); the test set takes
    % part ONLY in the final predict (passing the test set as ValidationData
    % would be an optimistic leak). The split was built above (shared with the
    % search subsample and with stages 4/5).
    fp_log(LG, 'info', 'Refitting the best configuration on the FULL train set (split by fp_make_split, seed=%d)...', cfg.seeds.split);
    ftr = idx_tr_f(ok(idx_tr_f)); fva = idx_va_f(ok(idx_va_f)); fte = idx_te_f(ok(idx_te_f));
    assert(isempty(intersect(fva, fte)), 'The validation and test sets of the refit intersect - the isolation is violated.');
    muF=mean(X(ftr,:),1); sgF=std(X(ftr,:),0,1); sgF(sgF==0)=1;
    ZtrF=(X(ftr,:)-muF)./sgF; ZvaF=(X(fva,:)-muF)./sgF; ZteF=(X(fte,:)-muF)./sgF;
    netB = local_train_one(ZtrF, Ylam(ftr), ZvaF, Ylam(fva), bp, true, net_seed);
    ypV = predict(netB, ZvaF);
    r2_val = 1 - sum((Ylam(fva)-ypV).^2)/sum((Ylam(fva)-mean(Ylam(fva))).^2);
    ypB = predict(netB, ZteF);   % the test set is used ONLY here (final estimate)
    r2B = 1 - sum((Ylam(fte)-ypB).^2)/sum((Ylam(fte)-mean(Ylam(fte))).^2);
    n_learn = local_count_learnables(netB);
    fp_log(LG, 'info', 'Early stopping used the validation set of %d rows; the test set (%d rows) was not used during training.', ...
           numel(fva), numel(fte));
    fp_log(LG, 'info', 'Best configuration on the FULL train set: val R2(lambda) = %.4f | test R2(lambda) = %.4f | learnable parameters: %d', ...
           r2_val, r2B, n_learn);
    % Confidence intervals of the test metrics clustered by ProcessID (95%)
    CIb = fp_cluster_ci(ProcessID(fte), Ylam(fte), ypB, cfg.perc.boot_B, cfg.seeds.boot);
    fp_log(LG, 'info', 'test R2(lambda) = %.4f [%.4f .. %.4f] (cluster bootstrap, B=%d, clusters=%d)', ...
           CIb.R2.point, CIb.R2.lo, CIb.R2.hi, cfg.perc.boot_B, CIb.n_clusters);
    save(fullfile(cfg.paths.data, cfg.files.bayes_result), 'bp', 'r2B', 'r2_val', 'muF', 'sgF', 'CIb', 'n_learn');

    % --- Single best_hparams.mat for the perceptron (all 6 parameters) -------
    hp = struct('depth', double(bp.depth), 'width', double(bp.width), ...
                'dropout', bp.dropout, 'lr', bp.lr, 'L2', bp.L2, ...
                'minibatch', double(bp.mbatch));
    save(fullfile(cfg.paths.data, cfg.files.best_hparams), 'hp');
    fp_log(LG, 'info', 'best_hparams.mat written (variant B): depth=%d width=%d dropout=%.3f LR=%.1e L2=%.1e batch=%d', ...
           hp.depth, hp.width, hp.dropout, hp.lr, hp.L2, hp.minibatch);

    S.best_point = struct('depth', double(bp.depth), 'width', double(bp.width), ...
                          'dropout', bp.dropout, 'lr', bp.lr, 'L2', bp.L2, 'minibatch', double(bp.mbatch));
    S.best_objective_valRMSE = min(res.ObjectiveTrace);
    S.val_R2_full = r2_val;
    S.test_R2_full = r2B;
    S.test_R2_ci = [CIb.R2.lo, CIb.R2.hi];
    S.n_learnables = n_learn;
    S.hp = hp;
end

%% --- Machine-readable summary and return value -----------------------------
S.elapsed_s = toc(t_stage);
fp_save_results(cfg, 'bayesopt_summary', S);
R = struct('best_hparams', fullfile(cfg.paths.data, cfg.files.best_hparams), 'summary', S);
fp_log(LG, 'info', 'Bayesian optimisation finished in %.1f s.', S.elapsed_s);
fp_log_close(LG);
end

%% =========================================================================
% HELPER FUNCTIONS
% =========================================================================

% --- Objective of bayesopt: validation RMSE of lambda (fixed seed for fairness)
function rmse = local_objective(p, Ztr, Ytr, Zva, Yva, net_seed)
    net = local_train_one(Ztr, Ytr, Zva, Yva, p, false, net_seed);
    yhat = predict(net, Zva);
    rmse = sqrt(mean((Yva - yhat).^2));
end

% --- Training of one network with the hyperparameters p (the architecture and
%     the options follow the perceptron: fc+relu+dropout repeated depth times;
%     adam, piecewise 0.8/15, selection of the best validation weights; the
%     search budget is reduced to 60 epochs / patience 10) --------------------
function net = local_train_one(Ztr, Ytr, Zva, Yva, p, verbose, net_seed)
    numF = size(Ztr,2);
    L = featureInputLayer(numF, 'Normalization', 'none');
    for k = 1:p.depth
        L = [L
             fullyConnectedLayer(p.width)
             reluLayer
             dropoutLayer(p.dropout)]; %#ok<AGROW>
    end
    layers = [L; fullyConnectedLayer(1); regressionLayer];
    iterPerEpoch = max(1, floor(numel(Ytr)/p.mbatch));
    options = trainingOptions('adam', ...
        'InitialLearnRate', p.lr, ...
        'LearnRateSchedule','piecewise','LearnRateDropFactor',0.8,'LearnRateDropPeriod',15, ...
        'L2Regularization', p.L2, ...
        'MaxEpochs', 60, 'MiniBatchSize', p.mbatch, ...
        'ValidationData', {Zva, Yva}, 'ValidationFrequency', iterPerEpoch, ...
        'ValidationPatience', 10, 'OutputNetwork','best-validation', ...
        'Shuffle','every-epoch', 'Verbose', verbose, 'Plots','none', ...
        'ExecutionEnvironment','auto');
    rng(net_seed, 'twister');
    net = trainNetwork(Ztr, Ytr, layers, options);
end

% --- Number of learnable parameters of the network (weights plus biases) ------
function n = local_count_learnables(net)
    n = 0;
    for L = 1:numel(net.Layers)
        ly = net.Layers(L);
        if isprop(ly, 'Weights') && ~isempty(ly.Weights), n = n + numel(ly.Weights); end
        if isprop(ly, 'Bias')    && ~isempty(ly.Bias),    n = n + numel(ly.Bias);    end
    end
end
