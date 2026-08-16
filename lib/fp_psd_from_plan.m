function Gx = fp_psd_from_plan(family, param, freq, fs, fscale)
% FP_PSD_FROM_PLAN - synthesis of a PSD from the plan: family (1 unimodal /
% 2 bimodal / 3 coloured 1/f^beta) plus the shape parameter (inversion of
% q_target). The peak centre(s) are randomised per process from the CURRENT
% random stream (diversity of nu0); determinism through the ProcessID substream
% is maintained by the calling code.
%
% The fifth argument fscale (default 1) is the LOG-UNIFORM scale of the
% frequency axis of the process: the reference shape is evaluated on the axis
% fr = freq/fscale, i.e. ALL characteristic frequencies (centres, widths, bands)
% are multiplied by fscale. The shape descriptors (q, gamma, Sk, Ku, CV_RMS) are
% invariant to this scale, whereas nu0 and f_dom scale with it, so the training
% domain in nu0 covers the field range 0.3-3 Hz (all-terrain vehicle, loader)
% WITHOUT changing the physics of the shapes. The upper limit of the content is
% guaranteed by the reference caps (<= 0.45*fs) and by fscale <= 1; the
% anti-aliasing margin for the frequency-modulating time warp is controlled by
% the generator (r_hi_eff).
%
% Family 2 uses the shared primitive fp_psd_bimodal ("low-frequency dominant
% mode plus a weak high-frequency mode", with the variance share kappa
% decreasing with the separation): the realised q reaches about 0.93, which
% covers the field range q = 0.77-0.91. The probe maps are built with THE SAME
% primitive.
    if nargin < 5 || isempty(fscale), fscale = 1; end
    fr = freq / max(fscale, eps);      % reference axis: the shape scales as a whole
    switch family
        case 1  % single Gaussian peak: width w = rho*fc -> q ~ rho/sqrt(2) (scale invariant)
            fc = 20 + rand*120;
            w  = max(param*fc, 0.5);
            Gx = exp(-((fr-fc)/w).^2);
        case 2  % bimodal: low-frequency dominant plus high-frequency mode, kappa(sep)
            fc1 = 8 * (0.85 + 0.3*rand);            % reference low-frequency centre ~[6.8, 9.2] Hz
            sep = min(param, 0.45*fs - fc1);        % content cap on the reference axis
            w1  = 2.5 + 1.5*rand;
            kj  = 0.85 + 0.3*rand;                  % soft jitter of kappa
            w2r = 0.06 + 0.04*rand;                 % relative width of the high-frequency mode
            Gx  = fp_psd_bimodal(fr, fc1, sep, w1, kj, w2r);
        case 3  % coloured noise 1/f^beta in the reference band [10,150] Hz
            beta = param; Gx = zeros(size(fr));
            band = (fr>=10) & (fr<=150);
            Gx(band) = 1 ./ (fr(band).^beta);
        otherwise
            Gx = exp(-((fr-40)/8).^2);
    end
    Gx = max(Gx, 0);
end
