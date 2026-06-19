function [xbest,fbest,info] = abc(f,bounds,nAbejas,maxIter,limit,a,maximizar)
%ABC Algoritmo de abejas artificiales simplificado.
if nargin < 3 || isempty(nAbejas), nAbejas = 40; end
if nargin < 4 || isempty(maxIter), maxIter = 100; end
if nargin < 5 || isempty(limit), limit = 20; end
if nargin < 6 || isempty(a), a = 1; end
if nargin < 7 || isempty(maximizar), maximizar = false; end
lb=bounds(:,1)'; ub=bounds(:,2)'; nFood=max(2,floor(nAbejas/2)); dim=numel(lb);
x = lb + rand(nFood,dim).*(ub-lb); vals=eval_rows(f,x); trials=zeros(nFood,1);
if maximizar, [fbest,idx]=max(vals); else, [fbest,idx]=min(vals); end
xbest=x(idx,:); hist=zeros(maxIter,2);
for it=1:maxIter
    for fase=1:2
        fit = fitness_vals(vals,maximizar); probs = fit/sum(fit);
        if fase==1, indices=1:nFood; else, indices = roulette_indices(probs,nFood); end
        for ii=indices
            k=randi(nFood); while k==ii, k=randi(nFood); end
            phi = -a + 2*a*rand(1,dim); v=min(max(x(ii,:)+phi.*(x(ii,:)-x(k,:)),lb),ub); fv=f(v');
            if better(fv,vals(ii),maximizar), x(ii,:)=v; vals(ii)=fv; trials(ii)=0; else, trials(ii)=trials(ii)+1; end
        end
    end
    for i=1:nFood
        if trials(i)>=limit, x(i,:)=lb+rand(1,dim).*(ub-lb); vals(i)=f(x(i,:)'); trials(i)=0; end
    end
    if maximizar, [cand,idx]=max(vals); else, [cand,idx]=min(vals); end
    if better(cand,fbest,maximizar), fbest=cand; xbest=x(idx,:); end
    hist(it,:)=[it fbest];
end
info.historial=hist; info.fuentes=x;
end

function idxs = roulette_indices(probs,n)
idxs=zeros(1,n); cdf=cumsum(probs(:));
for rr=1:n, idxs(rr)=find(rand<=cdf,1,'first'); end
end
function vals = eval_rows(f,x)
vals=zeros(size(x,1),1); for i=1:size(x,1), vals(i)=f(x(i,:)'); end
end
function y=better(a,b,maximizar)
if maximizar, y=a>b; else, y=a<b; end
end
function fit=fitness_vals(vals,maximizar)
fit=zeros(size(vals));
for i=1:numel(vals)
    if maximizar
        if vals(i)>=0, fit(i)=1+vals(i); else, fit(i)=1/(1+abs(vals(i))); end
    else
        if vals(i)>=0, fit(i)=1/(1+vals(i)); else, fit(i)=1+abs(vals(i)); end
    end
end
end
