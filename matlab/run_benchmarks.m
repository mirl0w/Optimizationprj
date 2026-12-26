function run_benchmarks
% Solves the same SVR duals and battery LPs as python/run_timing.py with MATLAB's own routines.
% Needs the Optimization Toolbox. The test problems are in data/ (written by python/run_timing.py).
root = fileparts(mfilename('fullpath'));
B = fullfile(root, 'data');
if ~isfolder(fullfile(root,'results')), mkdir(fullfile(root,'results')); end
X = readmatrix(fullfile(B, 'svr_X.csv')); y = readmatrix(fullfile(B, 'svr_y.csv'));
C = 0.3; ep = 0.02; g = 0.03; S = {};
for n = [50 100 200 400 800]
    d2 = sum(X(1:n,:).^2,2) + sum(X(1:n,:).^2,2)' - 2*X(1:n,:)*X(1:n,:)';
    K = exp(-g*max(d2,0)); yn = y(1:n); K = (K+K')/2;
    H = [K -K; -K K]; f = [ep-yn; ep+yn]; Aeq = [ones(1,n) -ones(1,n)];
    lb = zeros(2*n,1); ub = C*ones(2*n,1);
    o = optimoptions('quadprog','Algorithm','interior-point-convex','Display','off','OptimalityTolerance',1e-10);
    [t, x, it] = timed(@() quadprog(H,f,[],[],Aeq,0,lb,ub,[],o), 3);
    S(end+1,:) = {'quadprog interior point', n, t, .5*x'*H*x+f'*x, it}; %#ok<AGROW>
    if n <= 200
        o = optimoptions('fmincon','Algorithm','sqp','Display','off','SpecifyObjectiveGradient',true, ...
            'MaxIterations',2000,'MaxFunctionEvaluations',1e5,'OptimalityTolerance',1e-7);
        [t, x, it] = timed(@() fmincon(@(v) qp(v,H,f),zeros(2*n,1),[],[],Aeq,0,lb,ub,[],o), 1);
        S(end+1,:) = {'fmincon SQP', n, t, .5*x'*H*x+f'*x, it}; %#ok<AGROW>
    end
end
S = cell2table(S, 'VariableNames', {'solver','n','seconds','obj','it'}); disp(S)
writetable(S, fullfile(root,'results','timing_matlab_svr.csv'));

L = readmatrix(fullfile(B,'lp_load.csv')); V = readmatrix(fullfile(B,'lp_pv.csv')); R = {};
for alg = ["dual-simplex-highs","interior-point"]
    o = optimoptions('linprog','Algorithm',alg,'Display','off');
    ms = zeros(30,1); c = ms; its = ms; battery_lp(L(1,:)',V(1,:)',o);
    for i = 1:30
        r = zeros(3,1);
        for k = 1:3, tic; [c(i),its(i)] = battery_lp(L(i,:)',V(i,:)',o); r(k) = 1000*toc; end
        ms(i) = median(r);
    end
    R(end+1,:) = {char("linprog "+alg), median(ms), sum(c), mean(its)}; %#ok<AGROW>
end
R = cell2table(R, 'VariableNames', {'solver','ms','total','it'}); disp(R)
writetable(R, fullfile(root,'results','timing_matlab_lp.csv'));
end

function [J, gr] = qp(v, H, f)
Hv = H*v; J = .5*v'*Hv + f'*v; gr = Hv + f;
end

function [t, x, it] = timed(fn, reps)
r = zeros(reps,1);
for k = 1:reps, tic; [x,~,~,out] = fn(); r(k) = toc; end
t = median(r); it = out.iterations;
end
