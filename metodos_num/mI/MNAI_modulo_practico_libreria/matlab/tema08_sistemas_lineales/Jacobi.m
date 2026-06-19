function [x,iter,incre,history,residuals] = Jacobi(A,b,x0,tol,maxiter)
%JACOBI Metodo iterativo de Jacobi para Ax=b.

b = b(:); x0 = x0(:);
if any(abs(diag(A)) < eps)
    error('La matriz tiene elementos diagonales nulos.');
end
D = diag(diag(A)); L = tril(A,-1); U = triu(A,1);
H = -D\(L+U); q = D\b;
x = x0; iter = 0; incre = inf;
history = x0.'; residuals = norm(b-A*x0,inf);
while iter < maxiter && incre > tol
    x = H*x0 + q;
    incre = norm(x-x0,inf)/max(norm(x,inf),eps);
    iter = iter + 1;
    x0 = x;
    history(end+1,:) = x.'; %#ok<AGROW>
    residuals(end+1,1) = norm(b-A*x,inf); %#ok<AGROW>
end
if incre > tol
    warning('Jacobi:MaxIter','Se alcanzo maxiter sin cumplir la tolerancia.');
end
end
