function [cost, iters, plan] = battery_lp(load, pv, opts)
% Day-ahead battery schedule as a linear program (same model as python/battery.py).
% Variables: [import; export; charge; discharge; stored energy], 24 hours each.
if nargin < 1   % no inputs: use the first test day
    root = fileparts(mfilename('fullpath'));
    L = readmatrix(fullfile(root,'data','lp_load.csv'));
    V = readmatrix(fullfile(root,'data','lp_pv.csv'));
    load = L(1,:)'; pv = V(1,:)';
end
T = 24; E = 10; P = 5; eta = 0.95; emin = 1; e0 = 1;
price = 0.25*ones(T,1); price([1:7 23 24]) = 0.15; price(16:21) = 0.40; feed = 0.05*ones(T,1);
I = eye(T); Z = zeros(T);
f = [price; -feed; zeros(3*T,1)];
Aeq = [I -I -I I Z; Z Z -eta*I I/eta I-diag(ones(T-1,1),-1)];
beq = [load - pv; e0; zeros(T-1,1)];
lb = [zeros(4*T,1); emin*ones(T,1)]; ub = [inf(2*T,1); P*ones(2*T,1); E*ones(T,1)];
lb(end) = e0; ub(end) = e0;
if nargin < 3, opts = optimoptions('linprog','Display','off'); end
[x, cost, flag, out] = linprog(f, [], [], Aeq, beq, lb, ub, opts);
assert(flag == 1, 'linprog did not converge'); iters = out.iterations;
plan = array2table(reshape(x,T,5), 'VariableNames', {'import','export','charge','discharge','stored'});
if nargout == 0
    fprintf('Planned cost: $%.3f, iterations: %d\n', cost, iters); disp(plan)
end
end