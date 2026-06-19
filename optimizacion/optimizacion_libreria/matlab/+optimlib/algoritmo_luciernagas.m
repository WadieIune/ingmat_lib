function [xbest,fbest,info] = algoritmo_luciernagas(f,bounds,nluc,maxIter,alpha,beta0,gamma,maximizar)
%ALGORITMO_LUCIERNAGAS Metodo de luciernagas para optimizacion continua.
if nargin < 3 || isempty(nluc), nluc = 40; end
if nargin < 4 || isempty(maxIter), maxIter = 100; end
if nargin < 5 || isempty(alpha), alpha = 0.2; end
if nargin < 6 || isempty(beta0), beta0 = 1; end
if nargin < 7 || isempty(gamma), gamma = 1; end
if nargin < 8 || isempty(maximizar), maximizar = false; end
lb=bounds(:,1)'; ub=bounds(:,2)'; dim=numel(lb); x=lb+rand(nluc,dim).*(ub-lb); vals=eval_rows(f,x); hist=zeros(maxIter,2);
for it=1:maxIter
    for i=1:nluc
        for j=1:nluc
            if better(vals(j),vals(i),maximizar)
                r2=sum((x(i,:)-x(j,:)).^2); beta=beta0*exp(-gamma*r2);
                cand=min(max(x(i,:)+beta*(x(j,:)-x(i,:))+alpha*(rand(1,dim)-0.5).*(ub-lb),lb),ub);
                fv=f(cand');
                if better(fv,vals(i),maximizar), x(i,:)=cand; vals(i)=fv; end
            end
        end
    end
    alpha=0.97*alpha;
    if maximizar, [fbest,idx]=max(vals); else, [fbest,idx]=min(vals); end
    xbest=x(idx,:); hist(it,:)=[it fbest];
end
info.historial=hist; info.luciernagas=x;
end

function vals = eval_rows(f,x)
vals=zeros(size(x,1),1); for i=1:size(x,1), vals(i)=f(x(i,:)'); end
end
function y=better(a,b,maximizar)
if maximizar, y=a>b; else, y=a<b; end
end
