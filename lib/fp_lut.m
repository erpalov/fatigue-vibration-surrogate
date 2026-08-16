function y = fp_lut(xq, xg, yg, def)
% FP_LUT - table inversion/interpolation with clipping (projection of the target
% onto the boundary of the achievable range of the table). Shared by the planner
% and by the densification rounds.
    xg = xg(:); yg = yg(:);
    good = isfinite(xg) & isfinite(yg);
    xg = xg(good); yg = yg(good);
    if numel(xg) < 2, y = def * ones(size(xq)); return; end
    [xs, iu] = unique(xg); ys = yg(iu);
    xq = min(max(xq, xs(1)), xs(end));    % clip the targets into the achievable range
    y = interp1(xs, ys, xq, 'linear');
end
