function files = fp_savefig(cfg, fig, name, descr, source, keyvals, caption)
% FP_SAVEFIG - save a figure in two formats and register it in the figure index.
%   PNG (raster, cfg.fig.png_resolution dpi) + PDF (vector OR raster, according
%   to the policy cfg.fig.pdf_mode) + one row in figures/figures_index.csv:
%   file -> what is shown -> source script -> key numbers -> draft caption for
%   the paper.
%
% PDF EXPORT POLICY [CRITICAL] - WHY IT EXISTS.
%   A vector export (exportgraphics with ContentType='vector') of a heavy 3-D
%   scene WITH TRANSPARENCY terminates the MATLAB process ABNORMALLY: the vector
%   pipeline decomposes the transparent 3-D scene into a triangular mesh and
%   writes it into a memory buffer (draw2d::TriangleWeldingPainter -> QPicture ->
%   QDataStream -> QByteArray::resize); the buffer grows until the memory is
%   exhausted -> qBadAlloc -> std::terminate(). Observed on R2025b (figure
%   div_K3_cloud of the diversity stage: about 5.5 thousand transparent 3-D
%   markers; RDP session, software rendering).
%
%   IMPORTANT: a MATLAB try/catch does NOT catch this - the whole process dies
%   together with the interpreter, not a single command. A try/catch wrapper
%   around exportgraphics therefore gives NO protection: the only working
%   protection is not to hand such a scene to the vector export AT ALL. The
%   raster paths (PNG and PDF with ContentType='image') of the same scene work
%   normally - the figure stays a PDF, only its internal representation changes.
%
%   The decision is taken from three measurable properties of the scene
%   (local_scene_load):
%     n_prim   - number of vector primitives (markers, line vertices, facets);
%     is_3d    - whether an axes has a 3-D view (View ~= [0 90]);
%     has_alpha- whether an object has transparency (<1 or 'flat'/'interp').
%   The raster path is chosen if: n_prim > cfg.fig.vector_limit; OR the scene is
%   3-D and n_prim > cfg.fig.vector_limit_3d; OR the scene is 3-D with
%   transparency (the proven crash case; it is re-enabled only by
%   cfg.fig.allow_vector_alpha_3d). Histograms, lines, bars and box charts stay
%   vector.
%
%   The mode actually used for each figure is written to figures_index.csv
%   (column pdf_mode), so the reproducibility of the illustrations is preserved.
    if ~exist(cfg.paths.figures, 'dir'), mkdir(cfg.paths.figures); end
    P = local_policy(cfg);
    base = sprintf('%s_%s', name, cfg.vtag);
    fpng = fullfile(cfg.paths.figures, [base '.png']);
    fvec = fullfile(cfg.paths.figures, [base '.pdf']);

    % --- PNG (raster; always safe) -------------------------------------------
    try
        exportgraphics(fig, fpng, 'Resolution', P.png_resolution);
    catch
        print(fig, fpng, '-dpng', sprintf('-r%d', P.png_resolution));
    end
    files = {fpng};

    % --- Choice of the PDF mode according to the policy ----------------------
    [n_prim, has_alpha, is_3d] = local_scene_load(fig);
    switch lower(P.pdf_mode)
        case 'off'
            pdf_mode = 'off';
        case 'vector'
            pdf_mode = 'vector';        % forced; the caller takes the responsibility
        case 'image'
            pdf_mode = 'image';
        otherwise                       % 'auto'
            heavy = (n_prim > P.vector_limit) || ...
                    (is_3d && n_prim > P.vector_limit_3d) || ...
                    (is_3d && has_alpha && ~P.allow_vector_alpha_3d);
            if heavy, pdf_mode = 'image'; else, pdf_mode = 'vector'; end
    end

    % --- PDF ------------------------------------------------------------------
    if ~strcmp(pdf_mode, 'off')
        ok = false;
        try
            if strcmp(pdf_mode, 'vector')
                exportgraphics(fig, fvec, 'ContentType', 'vector');
            else
                exportgraphics(fig, fvec, 'ContentType', 'image', 'Resolution', P.pdf_resolution);
            end
            ok = true;
        catch
            try
                print(fig, fvec, '-dpdf', '-bestfit');    % fallback for older releases
                ok = true;
            catch
                try
                    fvec = fullfile(cfg.paths.figures, [base '.svg']);
                    print(fig, fvec, '-dsvg');
                    pdf_mode = [pdf_mode '_svg'];
                    ok = true;
                catch
                    pdf_mode = 'failed';
                end
            end
        end
        if ok, files{end+1} = fvec; end
    end

    % --- Figure index ---------------------------------------------------------
    idx = fullfile(cfg.paths.figures, 'figures_index.csv');
    row = table(string([base '.png']), string(descr), string(source), ...
                string(keyvals), string(caption), string(pdf_mode), ...
                double(n_prim), double(is_3d), double(has_alpha), ...
                'VariableNames', {'file', 'what', 'source_script', 'key_values', ...
                                  'caption_draft', 'pdf_mode', 'n_primitives', 'is_3d', 'has_alpha'});
    local_append_index(idx, row);
end

% --- Policy with safe defaults (works with a reduced configuration too) --------
function P = local_policy(cfg)
    P = struct('pdf_mode', 'auto', 'png_resolution', 300, 'pdf_resolution', 300, ...
               'vector_limit', 20000, 'vector_limit_3d', 1500, 'allow_vector_alpha_3d', false);
    if isfield(cfg, 'fig') && isstruct(cfg.fig)
        fn = fieldnames(P);
        for k = 1:numel(fn)
            if isfield(cfg.fig, fn{k}), P.(fn{k}) = cfg.fig.(fn{k}); end
        end
    end
end

% --- Estimation of the scene load: primitives, 3-D, transparency --------------
%     The DRAWN primitives are counted, not the source data: for a histogram it
%     is the number of bars (not numel(Data)), for a boxchart without outlier
%     markers it is a constant.
function [n, has_alpha, is_3d] = local_scene_load(fig)
    n = 0; has_alpha = false; is_3d = false;
    ax = findall(fig, 'Type', 'axes');
    for k = 1:numel(ax)
        if isprop(ax(k), 'View')
            v = get(ax(k), 'View');
            if numel(v) == 2 && (abs(v(1)) > 1e-6 || abs(v(2) - 90) > 1e-6)
                is_3d = true;
            end
        end
    end
    obj = findall(fig);
    aprops = {'MarkerFaceAlpha', 'MarkerEdgeAlpha', 'FaceAlpha', 'EdgeAlpha'};
    for k = 1:numel(obj)
        h = obj(k);
        try
            tp = get(h, 'Type');
        catch
            continue;
        end
        switch tp
            case {'scatter', 'line', 'errorbar', 'quiver', 'stair', 'bar', 'area', 'stem', 'functionline'}
                if isprop(h, 'XData'), n = n + numel(get(h, 'XData')); end
            case {'patch', 'surface'}
                if isprop(h, 'Faces') && ~isempty(get(h, 'Faces'))
                    n = n + size(get(h, 'Faces'), 1);
                elseif isprop(h, 'ZData')
                    n = n + numel(get(h, 'ZData'));
                elseif isprop(h, 'XData')
                    n = n + numel(get(h, 'XData'));
                end
            case 'histogram'
                if isprop(h, 'Values'), n = n + numel(get(h, 'Values')); end
            case 'boxchart'
                if isprop(h, 'MarkerStyle') && strcmpi(char(string(get(h, 'MarkerStyle'))), 'none')
                    n = n + 50;                      % whiskers/quartiles of the series, outliers not drawn
                elseif isprop(h, 'YData')
                    n = n + numel(get(h, 'YData'));
                end
            case 'image'
                n = n + 1;                           % a raster inside a vector figure is cheap
        end
        for p = 1:numel(aprops)
            if isprop(h, aprops{p})
                val = get(h, aprops{p});
                if isnumeric(val) && isscalar(val)
                    if val < 1 - 1e-9, has_alpha = true; end
                elseif ~isempty(val)
                    has_alpha = true;                % 'flat' | 'interp' | AlphaData
                end
            end
        end
    end
end

% --- Appending to the index with self-healing on a column schema change --------
%     If the existing index has a different number of columns (its header does
%     not match the current one), appending a row would fail. The old file is
%     renamed and the index is started anew.
function local_append_index(idx, row)
    if ~exist(idx, 'file')
        writetable(row, idx);
        return;
    end
    want = strjoin(row.Properties.VariableNames, ',');
    hdr = '';
    fid = fopen(idx, 'r');                 % the HEADER LINE is compared, not readtable:
    if fid > 0                             % fields with commas/quotes must not break the check
        hdr = fgetl(fid);
        fclose(fid);
    end
    if ischar(hdr) && strcmp(strtrim(hdr), want)
        writetable(row, idx, 'WriteMode', 'append');
        return;
    end
    [d, b, e] = fileparts(idx);            % the index header does not match the current schema:
    ts = char(datetime('now', 'Format', 'yyyyMMdd_HHmmss'));   % convention of fp_run_init/fp_log
    movefile(idx, fullfile(d, sprintf('%s_legacy_%s%s', b, ts, e)));
    writetable(row, idx);                  % the old file is kept, the index starts anew
end
