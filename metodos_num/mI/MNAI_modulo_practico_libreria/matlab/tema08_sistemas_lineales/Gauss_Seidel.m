function [x,iter,incre,history,residuals] = Gauss_Seidel(A,b,x0,tol,maxiter)
%GAUSS_SEIDEL Metodo iterativo de Gauss-Seidel para Ax=b.

b = b(:); x0 = x0(:); x = x0;
D = diag(diag(A)); L = tril(A,-1); U = triu(A,1);
M = D + L;
if rcond(M) < eps
    error('D+L es singular o casi singular.');
end
iter = 0; incre = inf; history = x0.'; residuals = norm(b-A*x0,inf);
while iter < maxiter && incre > tol
    x = M \ (b - U*x0);
    incre = norm(x-x0,inf)/max(norm(x,inf),eps);
    iter = iter + 1;
    x0 = x;
    history(end+1,:) = x.'; %#ok<AGROW>
    residuals(end+1,1) = norm(b-A*x,inf); %#ok<AGROW>
end
if incre > tol
    warning('GaussSeidel:MaxIter','Se alcanzo maxiter sin cumplir la tolerancia.');
end
end
