function [mejorRuta,mejorCosto,info] = aco_tsp(D,numHormigas,maxIter,alpha,beta,rho,Q,inicio)
%ACO_TSP Colonia de hormigas para TSP.
if nargin < 2 || isempty(numHormigas), numHormigas = 20; end
if nargin < 3 || isempty(maxIter), maxIter = 100; end
if nargin < 4 || isempty(alpha), alpha = 1; end
if nargin < 5 || isempty(beta), beta = 2; end
if nargin < 6 || isempty(rho), rho = 0.5; end
if nargin < 7 || isempty(Q), Q = 1; end
if nargin < 8 || isempty(inicio), inicio = 1; end
n = size(D,1); tau = ones(n,n)/(n*n); eta = zeros(n,n); idx = D>0 & isfinite(D); eta(idx) = 1./D(idx);
mejorCosto = inf; mejorRuta = []; hist = zeros(maxIter,2);
for it=1:maxIter
    rutas = zeros(numHormigas,n+1); costos = inf(numHormigas,1);
    for h=1:numHormigas
        ruta = zeros(1,n+1); ruta(1)=inicio; noVisit = true(1,n); noVisit(inicio)=false; ok = true;
        for paso=2:n
            i = ruta(paso-1); cand = find(noVisit & isfinite(D(i,:)) & D(i,:)>0);
            if isempty(cand), ok=false; break; end
            pesos = (tau(i,cand).^alpha).*(eta(i,cand).^beta);
            if sum(pesos)<=0, ok=false; break; end
            probs = pesos/sum(pesos); j = cand(find(rand <= cumsum(probs),1));
            ruta(paso)=j; noVisit(j)=false;
        end
        ruta(end)=inicio;
        if ok && isfinite(D(ruta(n),inicio))
            costos(h)=optimlib.route_cost(D,ruta,false);
        end
        rutas(h,:)=ruta;
        if costos(h) < mejorCosto, mejorCosto=costos(h); mejorRuta=ruta; end
    end
    tau = (1-rho)*tau;
    for h=1:numHormigas
        if ~isfinite(costos(h)), continue; end
        dep = Q/costos(h);
        for p=1:n
            i = rutas(h,p); j = rutas(h,p+1); tau(i,j)=tau(i,j)+dep; tau(j,i)=tau(j,i)+dep;
        end
    end
    hist(it,:)=[it mejorCosto];
end
info.historial = hist; info.feromonas = tau;
end
