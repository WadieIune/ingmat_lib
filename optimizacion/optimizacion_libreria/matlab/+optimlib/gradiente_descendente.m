function [xopt,fopt,info] = gradiente_descendente(f,grad,x0,tol,maxIter,modoPaso)
%GRADIENTE_DESCENDENTE Descenso por gradiente con paso Armijo o fijo.
if nargin < 4 || isempty(tol), tol = 1e-6; end
if nargin < 5 || isempty(maxIter), maxIter = 500; end
if nargin < 6 || isempty(modoPaso), modoPaso = 'armijo'; end
x = x0(:); hist = zeros(maxIter,numel(x)+3); success = false; msg = 'Maximo de iteraciones';
for k=1:maxIter
    g = grad(x); ng = norm(g); fx = f(x);
    hist(k,:) = [k x' fx ng];
    if ng < tol, success = true; msg = 'Gradiente pequeno'; break; end
    d = -g;
    if isnumeric(modoPaso)
        alpha = modoPaso;
    elseif strcmpi(modoPaso,'armijo')
        alpha = optimlib.armijo(f,grad,x,d);
    else
        phi = @(t) f(x+t*d);
        alpha = optimlib.busqueda_aurea(phi,0,1,tol,200);
    end
    xn = x + alpha*d;
    if norm(xn-x) < tol, x = xn; success = true; msg = 'Paso pequeno'; break; end
    x = xn;
end
xopt = x; fopt = f(xopt);
info.iter = k; info.success = success; info.message = msg; info.historial = hist(1:k,:);
end
