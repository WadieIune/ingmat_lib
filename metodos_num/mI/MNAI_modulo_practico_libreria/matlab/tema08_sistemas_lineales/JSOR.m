function [x,iter,incre,history,residuals] = JSOR(w,A,b,x0,tol,maxiter)
%JSOR Jacobi relajado: x_{k+1}=x_k+w D^{-1}(b-Ax_k).

b = b(:); x0 = x0(:);
d = diag(A);
if any(abs(d) < eps)
    error('La matriz tiene elementos diagonales nulos.');
end
Dinv = diag(1./d);
x = x0; iter = 0; incre = inf; history = x0.'; residuals = norm(b-A*x0,inf);
while iter < maxiter && incre > tol
    x = x0 + w*Dinv*(b - A*x0);
    incre = norm(x-x0,inf)/max(norm(x,inf),eps);
    iter = iter + 1;
    x0 = x;
    history(end+1,:) = x.'; %#ok<AGROW>
    residuals(end+1,1) = norm(b-A*x,inf); %#ok<AGROW>
end
if incre > tol
    warning('JSOR:MaxIter','Se alcanzo maxiter sin cumplir la tolerancia.');
end
end
