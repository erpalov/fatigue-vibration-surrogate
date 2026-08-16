function D = fp_load_dataset(cfg)
% FP_LOAD_DATASET - loading of the dataset (the full .mat when present,
% otherwise the Parquet table plus the metadata file).
% SINGLE loader of stages 3-6: the same set of fields and the same class
% categories everywhere. Part of the columns is read BY NAME when available
% (robustness against an incomplete schema).
    mat_name  = fullfile(cfg.paths.data, cfg.files.mat_full);
    data_name = fullfile(cfg.paths.data, cfg.files.dataset);
    meta_name = fullfile(cfg.paths.data, cfg.files.meta);
    if exist(mat_name, 'file')
        S = load(mat_name); T = S.Dataset;
        D.ClassName = T.ClassName;
        D.ClassCode = double(T.ClassName);   % categories built on the valueset 1:4
        D.source = mat_name;
    elseif exist(data_name, 'file') && exist(meta_name, 'file')
        T = parquetread(data_name);
        Mt = load(meta_name);
        D.ClassName = categorical(T.ClassCode, 1:4, Mt.class_names);
        D.ClassCode = T.ClassCode;
        D.source = data_name;
    else
        error(['Neither %s nor (%s + %s) was found.\n' ...
               'Run the generator first (stage 2).'], mat_name, data_name, meta_name);
    end
    D.Su=T.Su; D.a=T.a; D.b=T.b; D.RMS_realized=T.RMS_realized;
    D.gamma_spec=T.gamma_spec; D.q=T.q; D.nu0=T.nu0;
    D.Sk=T.Sk; D.Ku=T.Ku; D.CV_RMS=T.CV_RMS; D.I_max=T.I_max; D.CV_v0=T.CV_v0; D.E_TC=T.E_TC;
    D.Target=T.Target_log_D_T; D.ProcessID=T.ProcessID;
    D.Is_Stationary=logical(T.Is_Stationary);
    D.Scale_RMS=T.Scale_RMS;
    vn = T.Properties.VariableNames;
    if ismember('is_floored', vn), D.is_floored = logical(T.is_floored); else, D.is_floored = false(height(T),1); end
    if ismember('nu0_count', vn), D.nu0_count = T.nu0_count; else, D.nu0_count = T.nu0; end
    if ismember('CF_eq', vn),     D.CF_eq = T.CF_eq;         else, D.CF_eq = nan(height(T),1); end
    % --- optional columns (used when present) ---
    if ismember('Target_log_D_T_alt', vn), D.Target_alt = T.Target_log_D_T_alt; else, D.Target_alt = nan(height(T),1); end
    if ismember('is_over_unit', vn),  D.is_over_unit = logical(T.is_over_unit); else, D.is_over_unit = false(height(T),1); end
    if ismember('n_avg', vn),         D.n_avg = T.n_avg;                        else, D.n_avg = ones(height(T),1); end
    if exist(meta_name, 'file'), D.meta = load(meta_name); else, D.meta = struct(); end
end
