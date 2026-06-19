function [xopt,fopt,info] = newton_1d(df,d2f,x0,tol,maxIter,f)
%NEWTON_1D Newton para resolver df(x)=0 en optimizacion unidimensional.
if nargin < 4 || isempty(tol), tol = 1e-10; end
if nargin < 5 || isempty(maxIter), maxIter = 100; end
if nargin < 6, f = []; end
x = x0; hist = zeros(maxIter,3); success = false; msg = 'Maximo de iteraciones';
for k=1:maxIter
    g = df(x); h = d2f(x); hist(k,:) = [x g h];
    if abs(g) < tol, success = true; msg = 'Gradiente pequeno'; break; end
    if abs(h) < eps, msg = 'Segunda derivada casi nula'; break; end
    paso = g/h; x = x - paso;
    if abs(paso) < tol, success = true; msg = 'Paso pequeno'; break; end
end
xopt = x;
if isempty(f), fopt = df(xopt); else, fopt = f(xopt); end
info.iter = k; info.success = success; info.message = msg; info.historial = hist(1:k,:);
end
