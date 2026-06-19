function [mejor,mejorFit,info] = ga_binario(fitness,nBits,N,Gmax,pm,maximizar)
%GA_BINARIO Algoritmo genetico para cromosomas binarios.
if nargin < 4 || isempty(Gmax), Gmax = 100; end
if nargin < 5 || isempty(pm), pm = 1/nBits; end
if nargin < 6 || isempty(maximizar), maximizar = true; end
pob = randi([0 1],N,nBits); hist = zeros(Gmax,2); mejorFit = -inf; if ~maximizar, mejorFit = inf; end
mejor = pob(1,:);
for g=1:Gmax
    vals = zeros(N,1);
    for i=1:N, vals(i)=fitness(pob(i,:)); end
    if maximizar, [valsOrd,idx]=sort(vals,'descend'); else, [valsOrd,idx]=sort(vals,'ascend'); end
    if (maximizar && valsOrd(1)>mejorFit) || (~maximizar && valsOrd(1)<mejorFit)
        mejorFit = valsOrd(1); mejor = pob(idx(1),:);
    end
    nueva = pob(idx(1),:); % elitismo simple
    while size(nueva,1) < N
        p1 = torneo(pob,vals,maximizar); p2 = torneo(pob,vals,maximizar);
        corte = randi([1 nBits-1]);
        h1 = [p1(1:corte) p2(corte+1:end)]; h2 = [p2(1:corte) p1(corte+1:end)];
        mut = rand(1,nBits)<pm; h1(mut) = 1 - h1(mut);
        mut = rand(1,nBits)<pm; h2(mut) = 1 - h2(mut);
        nueva = [nueva; h1; h2]; %#ok<AGROW>
    end
    pob = nueva(1:N,:); hist(g,:) = [g mejorFit];
end
info.historial = hist; info.poblacion = pob;
end

function p = torneo(pob,vals,maximizar)
N = size(pob,1); idx = randperm(N,2);
if maximizar
    [~,j] = max(vals(idx));
else
    [~,j] = min(vals(idx));
end
p = pob(idx(j),:);
end
