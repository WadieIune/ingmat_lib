function [h1,h2] = crossover_ciclico(p1,p2,fijarInicio)
%CROSSOVER_CICLICO Cruce ciclico para permutaciones.
if nargin < 3 || isempty(fijarInicio), fijarInicio = false; end
n = numel(p1); h1 = zeros(1,n); h2 = zeros(1,n); visitado = false(1,n); ciclo = 0;
while ~all(visitado)
    idx = find(~visitado,1); inds = [];
    while ~visitado(idx)
        visitado(idx) = true; inds(end+1) = idx; %#ok<AGROW>
        idx = find(p1 == p2(idx),1);
    end
    if mod(ciclo,2) == 0
        h1(inds) = p1(inds); h2(inds) = p2(inds);
    else
        h1(inds) = p2(inds); h2(inds) = p1(inds);
    end
    ciclo = ciclo + 1;
end
if fijarInicio
    s = p1(1); h1 = [s h1(h1~=s)]; h2 = [s h2(h2~=s)];
end
end
