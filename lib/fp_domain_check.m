function OC = fp_domain_check(X, feat_names, domain)
% FP_DOMAIN_CHECK - applicability check of the surrogate: membership of a
% feature vector in the training domain of the network [MAJOR]. Reads the
% domain structure that the perceptron stage stores in every network file
% (see local_build_domain in perceptr.m).
%
% INPUT:
%   X          - n-by-p feature matrix in the order of feat_names;
%   feat_names - cellstr with the column names of X (the COMPOSITION must match
%                domain.feat_names; the order is aligned automatically, a
%                mismatch of the composition raises an error, because a silent
%                feature mismatch is more dangerous than a failure);
%   domain     - structure: feat_names, q_lo/q_hi (percentiles p0.5/p99.5 over
%                TRAIN), q25/q75 (IQR scale), ku_clip, shape_kind
%                ('alphaShape'|'convhull'|'none'), shape | (hull_pts, A, b).
%
% OUTPUT OC:
%   .in_range  n-by-1 - all features inside the corridors [q_lo, q_hi];
%   .in_shape  n-by-1 - the triple {q, min(Ku, ku_clip), CV_RMS} inside the
%                       training cloud;
%   .is_ood    n-by-1 - ~in_range | ~in_shape (rows with NaN are always OOD);
%   .exceed    n-by-p - amount by which the corridor is exceeded, IN UNITS OF
%                       IQR (q75-q25; 0 inside the corridor; for a degenerate
%                       IQR the corridor width is used);
%   .worst_feat n-by-1 - index of the feature with the largest exceed (0 if
%                       inside);
%   .feat_names, .shape_kind - echoed for the reports.
    assert(isstruct(domain) && isfield(domain, 'feat_names'), ...
        'fp_domain_check: domain has no feat_names (network without an OOD domain?).');
    fn_in  = cellstr(feat_names(:)');
    fn_dom = cellstr(domain.feat_names(:)');
    assert(isequal(sort(fn_in), sort(fn_dom)), ...
        'fp_domain_check: feature COMPOSITION differs from the network domain: [%s] vs [%s].', ...
        strjoin(fn_in, ','), strjoin(fn_dom, ','));
    [~, perm] = ismember(fn_dom, fn_in);   % X(:,perm) is in the domain order
    Xd = X(:, perm);
    n = size(Xd, 1); p = size(Xd, 2);

    q_lo = domain.q_lo(:)'; q_hi = domain.q_hi(:)';
    if isfield(domain, 'q25') && isfield(domain, 'q75')
        scale = max(domain.q75(:)' - domain.q25(:)', eps);
    else
        scale = max(q_hi - q_lo, eps);     % fallback for domains without q25/q75
    end
    over  = max(Xd - repmat(q_hi, n, 1), 0);
    under = max(repmat(q_lo, n, 1) - Xd, 0);
    exceed = (over + under) ./ repmat(scale, n, 1);
    nanrow = any(~isfinite(Xd), 2);
    exceed(~isfinite(exceed)) = Inf;

    in_range = all(Xd >= repmat(q_lo, n, 1) & Xd <= repmat(q_hi, n, 1), 2) & ~nanrow;

    % --- Shape of the training cloud {q, Ku(clipped), CV_RMS} ---------------
    in_shape = true(n, 1);
    iq  = find(strcmp(fn_dom, 'q'), 1);
    iKu = find(strcmp(fn_dom, 'Ku'), 1);
    iCV = find(strcmp(fn_dom, 'CV_RMS'), 1);
    kind = 'none';
    if isfield(domain, 'shape_kind'), kind = domain.shape_kind; end
    if ~isempty(iq) && ~isempty(iKu) && ~isempty(iCV) && ~strcmp(kind, 'none')
        ku_clip = 25; if isfield(domain, 'ku_clip'), ku_clip = domain.ku_clip; end
        trip = [Xd(:, iq), min(Xd(:, iKu), ku_clip), Xd(:, iCV)];
        okt = all(isfinite(trip), 2);
        switch kind
            case 'alphaShape'
                in_shape(okt) = inShape(domain.shape, trip(okt,1), trip(okt,2), trip(okt,3));
            case 'convhull'
                tol = 1e-9;
                in_shape(okt) = all(domain.A * trip(okt,:)' <= domain.b + tol, 1)';
        end
        in_shape(~okt) = false;
    end
    in_shape(nanrow) = false;

    [mx, wf] = max(exceed, [], 2);
    wf(mx <= 0) = 0;

    OC = struct('in_range', in_range, 'in_shape', in_shape, ...
                'is_ood', ~in_range | ~in_shape, ...
                'exceed', exceed, 'worst_feat', wf, ...
                'feat_names', {fn_dom}, 'shape_kind', kind);
end
