function [xopt,fopt,info] = busqueda_dicotomica(f,a,b,epsilon,tol,maxIter)
%BUSQUEDA_DICOTOMICA Minimiza f unimodal en [a,b].
if nargin < 4 || isempty(epsilon), epsilon = 1e-5; end
if nargin < 5 || isempty(tol), tol = 1e-6; end
if nargin < 6 || isempty(maxIter), maxIter = 1000; end
hist = zeros(maxIter,4); k = 0;
while (b-a) > tol && k < maxIter
    k = k+1;
    xm = (a+b)/2;
    x1 = xm - epsilon/2; x2 = xm + epsilon/2;
    if f(x1) <= f(x2)
        b = x2;
    else
        a = x1;
    end
    hist(k,:) = [a x1 x2 b];
end
xopt = (a+b)/2; fopt = f(xopt);
info.iter = k; info.intervalo = [a b]; info.historial = hist(1:k,:);
end
