function BS = fp_block_stats(signal, N_win, fs, T_total)
% FP_BLOCK_STATS - block-wise non-stationarity descriptors and counting quantities.
% The definitions are IDENTICAL to the generator core (CV_RMS is the same
% quantity as in the achievability probe):
%   CV_RMS   = std(block RMS)/mean(block RMS);
%   I_max    = max(block RMS)/mean(block RMS);
%   CV_v0    - variation of the upward zero-crossing rate across blocks;
%   E_TC     - temporal centroid of the energy, normalised by T_total;
%   nu0_count - upward zero-crossing rate of the WHOLE record (counting based).
% Shared primitive of the probe and of the generator: one definition of each
% statistic for the whole pipeline.
%
% T_total CONTRACT: T_total MUST equal the actual duration of signal, i.e.
% numel(signal)/fs, otherwise E_TC and nu0_count acquire a hidden
% multiplicative shift. Every call in the pipeline (generator, probe, field
% validation with windows of variable length) passes the actual duration; the
% check is performed in the CALLING code (an assert here would break the
% parfor core of the generator at boundary lengths because of the rounding of
% N_time, so the contract is stated by this comment and verified in the field
% validation stage).
%
% Note on CV_v0 (variation of the zero-crossing rate across blocks): a purely
% multiplicative envelope A(t)>0 does not move the zero crossings of the
% carrier, so for processes WITHOUT frequency modulation CV_v0 carries only the
% counting statistics of the blocks. CV_v0 becomes a design variable through the
% frequency-modulating warp of the time axis in the generator (fp_time_warp
% modulates the zero-crossing rate block by block). The definition of the
% statistic itself does not depend on how the variation is excited.
    signal = signal(:);
    BS = struct('CV_RMS', 0, 'I_max', 1, 'CV_v0', 0, 'E_TC', 0.5, 'nu0_count', NaN);
    upcross_tot = sum((signal(1:end-1) <= 0) & (signal(2:end) > 0));
    BS.nu0_count = upcross_tot / T_total;
    n_blocks = floor(numel(signal) / N_win);
    if n_blocks < 2, return; end
    x_matrix = reshape(signal(1:n_blocks*N_win), N_win, n_blocks);
    RMS_i = rms(x_matrix, 1)';
    upcrossings = sum((x_matrix(1:end-1,:) <= 0) & (x_matrix(2:end,:) > 0), 1)';
    v0_i = upcrossings / (N_win/fs);
    mu_RMS = max(mean(RMS_i), 1e-10);
    BS.CV_RMS = std(RMS_i, 0) / mu_RMS;
    BS.I_max  = max(RMS_i) / mu_RMS;
    mu_v0 = max(mean(v0_i), 1e-10);
    BS.CV_v0 = std(v0_i, 0) / mu_v0;
    t_blocks = ((1:n_blocks)' - 0.5) * (N_win/fs);
    sum_rms_sq = max(sum(RMS_i.^2), 1e-10);
    BS.E_TC = sum(t_blocks .* (RMS_i.^2)) / (T_total * sum_rms_sq);
end
