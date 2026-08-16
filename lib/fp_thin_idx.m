function idx = fp_thin_idx(n, max_n)
% FP_THIN_IDX - DETERMINISTIC thinning of a point cloud for the figures [MAJOR].
% Returns the column of indices 1:step:n, but not more than max_n of them.
%
% WHY. The number of points in the scatter clouds grows linearly with
% N_samples: at N_samples = 1e5 the "predicted versus actual" panel of the
% perceptron receives about 4.7e5 markers and the cloud {q,Ku,CV} of the field
% validation stage receives all training processes (about 5e4). A vector export
% of such scenes is forbidden by the fp_savefig policy (see its header), but
% even raster rendering with a software OpenGL becomes slow and
% memory-consuming. The cap cfg.fig.max_scatter_points limits ONLY the drawing -
% all numbers, metrics and tables are computed on the complete data.
%
% The thinning is regular (a step) rather than random: the reproducibility of
% the figures does not depend on the state of the random number generators (the
% determinism invariant of the pipeline). For clouds ordered by ProcessID a
% regular step is uncorrelated with the features, so it introduces no bias in
% the shape of the cloud.
    n = double(n);
    if nargin < 2 || isempty(max_n) || ~isfinite(max_n) || max_n <= 0 || n <= max_n
        idx = (1:n)';
        return;
    end
    step = ceil(n / max_n);
    idx = (1:step:n)';
end
