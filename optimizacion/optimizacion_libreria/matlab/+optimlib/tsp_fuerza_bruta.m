function [mejorRuta,mejorCosto,info] = tsp_fuerza_bruta(D,inicio)
%TSP_FUERZA_BRUTA TSP exacto por enumeracion de permutaciones.
if nargin < 2 || isempty(inicio), inicio = 1; end
n = size(D,1); ciudades = setdiff(1:n,inicio); rutas = perms(ciudades);
mejorCosto = inf; mejorRuta = [];
for i=1:size(rutas,1)
    ruta = [inicio rutas(i,:) inicio];
    costo = optimlib.route_cost(D,ruta,false);
    if costo < mejorCosto
        mejorCosto = costo; mejorRuta = ruta;
    end
end
info.numRutas = size(rutas,1);
end
