function [xopt,fopt,info] = newton_nd(f,grad,hess,x0,tol,maxIter,usarArmijo)
%NEWTON_ND Metodo de Newton multidimensional para minimizar f.
if nargin < 5 || isempty(tol), tol = 1e-8; end
if nargin < 6 || isempty(maxIter), maxIter = 100; end
if nargin < 7 || isempty(usarArmijo), usarArmijo = true; end
x = x0(:); hist = zeros(maxIter,numel(x)+3); success = false; msg = 'Maximo de iteraciones';
for k=1:maxIter
    g = grad(x); H = hess(x); fx = f(x); ng = norm(g);
    hist(k,:) = [k x' fx ng];
    if ng < tol, success = true; msg = 'Gradiente pequeno'; break; end
    p = -H\g;
    if g'*p >= 0, p = -g; end
    if usarArmijo
        alpha = optimlib.armijo(f,grad,x,p);
    else
        alpha = 1;
    end
    xn = x + alpha*p;
    if norm(xn-x) < tol, x = xn; success = true; msg = 'Paso pequeno'; break; end
    x = xn;
end
xopt = x; fopt = f(xopt);
info.iter = k; info.success = success; info.message = msg; info.historial = hist(1:k,:);
end
