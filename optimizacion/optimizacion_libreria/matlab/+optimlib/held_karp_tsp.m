function [rutaOpt,costoOpt,info] = held_karp_tsp(D,inicio)
%HELD_KARP_TSP TSP exacto por programacion dinamica. Indices 1..n.
if nargin < 2 || isempty(inicio), inicio = 1; end
n = size(D,1); vertices = setdiff(1:n,inicio); m = numel(vertices);
Nsub = 2^m; C = inf(Nsub,n); P = zeros(Nsub,n);
for jj=1:m
    j = vertices(jj); mask = bitshift(1,jj-1);
    C(mask+1,j) = D(inicio,j); P(mask+1,j) = inicio;
end
for s=2:m
    combs = nchoosek(1:m,s);
    for rr=1:size(combs,1)
        mask = 0;
        for t=combs(rr,:), mask = bitor(mask,bitshift(1,t-1)); end
        for jj=combs(rr,:)
            j = vertices(jj); prevMask = bitset(mask,jj,0);
            best = inf; pred = 0;
            for kk=combs(rr,:)
                if kk == jj, continue; end
                k = vertices(kk); cand = C(prevMask+1,k) + D(k,j);
                if cand < best, best = cand; pred = k; end
            end
            C(mask+1,j) = best; P(mask+1,j) = pred;
        end
    end
end
fullMask = Nsub-1; costoOpt = inf; last = 0;
for jj=1:m
    j = vertices(jj); cand = C(fullMask+1,j) + D(j,inicio);
    if cand < costoOpt, costoOpt = cand; last = j; end
end
back = last; mask = fullMask;
while last ~= inicio
    idx = find(vertices == last,1);
    pred = P(mask+1,last);
    mask = bitset(mask,idx,0);
    last = pred;
    if last ~= inicio, back(end+1)=last; end %#ok<AGROW>
end
rutaOpt = [inicio fliplr(back) inicio];
info.C = C; info.P = P;
end
