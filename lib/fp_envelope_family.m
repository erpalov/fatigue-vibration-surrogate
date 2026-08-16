function A = fp_envelope_family(family, depth, t, T_total, fs)
% FP_ENVELOPE_FAMILY - families of envelopes A(t)>=0 with depth in [0,1].
% Shared primitive of the probe and of the generator. Randomness (burst/gap) is
% taken from the CURRENT global random stream (determinism is provided by the
% ProcessID substream).
% family: 1|'linear', 2|'switching', 3|'burst', 4|'gap'.
% The slow families (linear/switching/gap) preserve the PSD of the carrier;
% burst widens the spectrum slightly, which is accounted for by measuring q on
% the realised signal.
    if ischar(family) || isstring(family)
        family = find(strcmp(char(family), {'linear', 'switching', 'burst', 'gap'}), 1);
    end
    N = numel(t); A = ones(N, 1);
    switch family
        case 1  % linear decay of depth: A from 1 down to (1-depth)
            A = 1 - depth * (t / T_total);
        case 2  % switching between levels 1/(1-depth): deterministic, monotone
            n_seg = 6; blk = max(floor(N / n_seg), 1); lo = max(1 - depth, 0.05);
            A = ones(N, 1);
            for k = 1:n_seg
                i0 = (k-1)*blk + 1; i1 = min(k*blk, N);
                if mod(k, 2) == 0, A(i0:i1) = lo; end   % even segments: low level
            end
            A = movmean(A, max(round(0.03 * fs), 3));   % smoothing of segment edges
        case 3  % burst: persistent active windows plus a floor (high CV_RMS/chi4)
            n_blk = 12; blk = max(floor(N / n_blk), 1);
            duty = max(0.5 * (1 - depth), 0.08); floorv = max(0.3 * (1 - depth), 0.03);
            active = rand(n_blk, 1) < duty;
            if ~any(active), active(randi(n_blk)) = true; end
            A = floorv * ones(N, 1);
            for k = 1:n_blk
                i0 = (k-1)*blk + 1; i1 = min(k*blk, N);
                if active(k), A(i0:i1) = 1; end
            end
            A = movmean(A, max(round(0.02 * fs), 3));   % light smoothing of block edges
        case 4  % gap: a single long drop of depth "depth"
            g0 = 0.3 + 0.4 * rand; g1 = g0 + 0.2 + 0.3 * rand;
            A(t >= g0 * T_total & t < g1 * T_total) = max(1 - depth, 0.02);
            A = movmean(A, max(round(0.2 * fs), 3));
        otherwise  % safeguard: an unforeseen family falls back to stationary (A = 1)
            A = ones(N, 1);
    end
    A = max(A, 0);
end
