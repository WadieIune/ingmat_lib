function alpha = armijo(f,grad,x,d,alpha0,rho,c,maxIter)
%ARMIJO Busqueda lineal por contraccion de paso.
if nargin < 5 || isempty(alpha0), alpha0 = 1; end
if nargin < 6 || isempty(rho), rho = 0.5; end
if nargin < 7 || isempty(c), c = 1e-4; end
if nargin < 8 || isempty(maxIter), maxIter = 50; end
alpha = alpha0; fx = f(x); gd = grad(x)'*d;
if gd >= 0, error('d no es direccion de descenso.'); end
for k=1:maxIter
    if f(x + alpha*d) <= fx + c*alpha*gd
        return
    end
    alpha = rho*alpha;
end
end
