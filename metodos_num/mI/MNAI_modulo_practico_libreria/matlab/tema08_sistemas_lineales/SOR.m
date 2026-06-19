function [x,iter,incre,history,residuals] = SOR(w,A,b,x0,tol,maxiter)
%SOR Metodo de sobre-relajacion sucesiva.

if w <= 0 || w >= 2
    warning('SOR:Omega','Para muchas matrices SPD se requiere 0<w<2.');
end
b = b(:); x0 = x0(:);
D = diag(diag(A)); L = tril(A,-1); U = triu(A,1);
M = D + w*L;
N = (1-w)*D - w*U;
if rcond(M) < eps
    error('D+wL es singular o casi singular.');
end
x = x0; iter = 0; incre = inf; history = x0.'; residuals = norm(b-A*x0,inf);
while iter < maxiter && incre > tol
    x = M \ (N*x0 + w*b);
    incre = norm(x-x0,inf)/max(norm(x,inf),eps);
    iter = iter + 1;
    x0 = x;
    history(end+1,:) = x.'; %#ok<AGROW>
    residuals(end+1,1) = norm(b-A*x,inf); %#ok<AGROW>
end
if incre > tol
    warning('SOR:MaxIter','Se alcanzo maxiter sin cumplir la tolerancia.');
end
end
