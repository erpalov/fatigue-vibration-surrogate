classdef pinballRegressionLayer < nnet.layer.RegressionLayer
% PINBALLREGRESSIONLAYER - quantile (pinball) loss function for regression.
% For tau>0.5 the optimum is the upper tau-quantile of the conditional
% distribution: the network is systematically pushed upwards, which suppresses
% the underestimation of damage (the anti-conservative tail of the fourth
% quartile). Used by the perceptron stage as an alternative output layer for the
% production target.
%   L(e) = mean( max(tau*e, (tau-1)*e) ),  e = T - Y.
    properties
        Tau
    end
    methods
        function layer = pinballRegressionLayer(name, tau)
            layer.Name = name;
            layer.Tau  = tau;
            layer.Description = sprintf('Pinball (quantile) loss, tau=%.2f', tau);
        end
        function loss = forwardLoss(layer, Y, T)
            E = T - Y;
            L = max(layer.Tau .* E, (layer.Tau - 1) .* E);
            N = size(Y, ndims(Y));            % the observations are the last dimension
            loss = sum(L, 'all') / N;
        end
        function dLdY = backwardLoss(layer, Y, T)
            E = T - Y;
            N = size(Y, ndims(Y));
            dLdY = (-(layer.Tau) .* (E > 0) + (1 - layer.Tau) .* (E <= 0)) / N;
            dLdY = cast(dLdY, 'like', Y);
        end
    end
end
