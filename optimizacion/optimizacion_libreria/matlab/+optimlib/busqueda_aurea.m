function [xopt,fopt,info] = busqueda_aurea(f,a,b,tol,maxIter)
%BUSQUEDA_AUREA Busqueda de seccion aurea para minimizar f en [a,b].
if nargin < 4 || isempty(tol), tol = 1e-6; end
if nargin < 5 || isempty(maxIter), maxIter = 1000; end
tau = (sqrt(5)-1)/2;
y = a + (1-tau)*(b-a); z = a + tau*(b-a);
fy = f(y); fz = f(z); hist = zeros(maxIter,4); k = 0;
while (b-a) > tol && k < maxIter
    k = k+1; hist(k,:) = [a y z b];
    if fy > fz
        a = y; y = z; fy = fz; z = a + tau*(b-a); fz = f(z);
    else
        b = z; z = y; fz = fy; y = a + (1-tau)*(b-a); fy = f(y);
    end
end
xopt = (a+b)/2; fopt = f(xopt);
info.iter = k; info.intervalo = [a b]; info.historial = hist(1:k,:);
end
