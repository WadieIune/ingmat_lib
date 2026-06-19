function [xbest,fbest,info] = pso(f,bounds,npart,maxIter,w,c1,c2,maximizar)
%PSO Particle Swarm Optimization para funciones reales.
% bounds es matriz d x 2 con [lb ub].
if nargin < 3 || isempty(npart), npart = 50; end
if nargin < 4 || isempty(maxIter), maxIter = 100; end
if nargin < 5 || isempty(w), w = 0.7; end
if nargin < 6 || isempty(c1), c1 = 1.4; end
if nargin < 7 || isempty(c2), c2 = 1.4; end
if nargin < 8 || isempty(maximizar), maximizar = false; end
lb = bounds(:,1)'; ub = bounds(:,2)'; dim = numel(lb);
x = lb + rand(npart,dim).*(ub-lb);
v = (rand(npart,dim)*2-1).*(ub-lb)*0.1;
pbest = x; vals = eval_rows(f,x); pbestVals = vals;
if maximizar, [fbest,idx]=max(vals); else, [fbest,idx]=min(vals); end
xbest = x(idx,:); hist = zeros(maxIter,2);
for it=1:maxIter
    v = w*v + c1*rand(npart,dim).*(pbest-x) + c2*rand(npart,dim).*(xbest-x);
    x = min(max(x+v,lb),ub);
    vals = eval_rows(f,x);
    if maximizar, improved = vals > pbestVals; else, improved = vals < pbestVals; end
    pbest(improved,:) = x(improved,:); pbestVals(improved) = vals(improved);
    if maximizar, [cand,idx]=max(pbestVals); better = cand > fbest; else, [cand,idx]=min(pbestVals); better = cand < fbest; end
    if better, fbest = cand; xbest = pbest(idx,:); end
    hist(it,:) = [it fbest];
end
info.historial = hist; info.pbest = pbest;
end

function vals = eval_rows(f,x)
vals = zeros(size(x,1),1);
for i=1:size(x,1), vals(i)=f(x(i,:)'); end
end
