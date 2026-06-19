function c = route_cost(D,ruta,cerrar)
%ROUTE_COST Costo de una ruta. Indices MATLAB 1..n.
if nargin < 3 || isempty(cerrar), cerrar = true; end
ruta = ruta(:)';
if cerrar && ruta(1) ~= ruta(end), ruta = [ruta ruta(1)]; end
c = 0;
for i=1:(numel(ruta)-1)
    c = c + D(ruta(i),ruta(i+1));
end
end
