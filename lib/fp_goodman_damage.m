function G = fp_goodman_damage(Count, Range, Mean, V_scale, Su, a, b, goodman_mode, floor_mode, N_floor)
% FP_GOODMAN_DAMAGE - Miner damage at a single intensity level from rainflow
% cycles with the Goodman mean-stress correction. The formulae are identical to
% the generator core; the convention is selected by an argument:
%   'full_benefit' - a compressive mean gives the full benefit (denom may be >1);
%   'no_benefit'   - the benefit of compression is cut off (denom <= 1), the
%                    safety-oriented contour.
% Returns: Damage (the sum), dmg_i (per-cycle contributions), Sm_valid (means of
% the valid cycles) - used for the shares of compressive damage.
    S_a = (Range/2) * V_scale;  S_m = Mean * V_scale;
    switch goodman_mode
        case 'full_benefit', denom_g = max(1 - S_m./Su, 1e-3);
        case 'no_benefit',   denom_g = max(min(1 - S_m./Su, 1), 1e-3);
        otherwise, error('Unknown Goodman mode: %s', goodman_mode);
    end
    S_eq = S_a ./ denom_g;
    N_cycles = (S_eq./a).^(1/b);
    if strcmp(floor_mode, 'clamp'), N_cycles = max(N_cycles, N_floor); end
    valid_idx_rf = ~isnan(N_cycles) & (N_cycles > 0);
    dmg_i = Count(valid_idx_rf) ./ N_cycles(valid_idx_rf);
    G = struct();
    G.Damage   = sum(dmg_i);
    G.dmg_i    = dmg_i;
    G.Sm_valid = S_m(valid_idx_rf);
end
