function [mejorRuta,mejorCosto,info] = ga_tsp(D,N,Gmax,pm,inicio)
%GA_TSP Algoritmo genetico para TSP con cruce ciclico.
if nargin < 2 || isempty(N), N = 60; end
if nargin < 3 || isempty(Gmax), Gmax = 200; end
if nargin < 4 || isempty(pm), pm = 0.2; end
if nargin < 5 || isempty(inicio), inicio = 1; end
n = size(D,1); otros = setdiff(1:n,inicio); pob = zeros(N,n);
for i=1:N, pob(i,:) = [inicio otros(randperm(numel(otros)))]; end
mejorCosto = inf; mejorRuta = pob(1,:); hist = zeros(Gmax,2);
for g=1:Gmax
    costos = zeros(N,1);
    for i=1:N, costos(i)=optimlib.route_cost(D,pob(i,:),true); end
    [costosOrd,idx]=sort(costos,'ascend');
    if costosOrd(1) < mejorCosto, mejorCosto=costosOrd(1); mejorRuta=pob(idx(1),:); end
    nueva = pob(idx(1:min(2,N)),:);
    while size(nueva,1)<N
        p1 = pob(torneo_min(costos),:); p2 = pob(torneo_min(costos),:);
        [h1,h2] = optimlib.crossover_ciclico(p1,p2,true);
        if rand < pm, h1 = swap_mut(h1,true); end
        if rand < pm, h2 = swap_mut(h2,true); end
        nueva = [nueva; h1; h2]; %#ok<AGROW>
    end
    pob = nueva(1:N,:); hist(g,:)=[g mejorCosto];
end
mejorRuta = [mejorRuta inicio];
info.historial = hist; info.poblacion = pob;
end

function idx = torneo_min(costos)
N = numel(costos); cand = randperm(N,2); [~,j]=min(costos(cand)); idx=cand(j);
end

function r = swap_mut(r,fijarInicio)
lo = 1 + fijarInicio; idx = lo-1 + randperm(numel(r)-lo+1,2); tmp = r(idx(1)); r(idx(1))=r(idx(2)); r(idx(2))=tmp;
end
