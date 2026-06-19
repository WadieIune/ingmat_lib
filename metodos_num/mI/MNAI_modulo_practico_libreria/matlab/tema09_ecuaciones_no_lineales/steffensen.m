function [raiz,iter,ACOC,hist] = steffensen(f,x0,tol,maxiter)
%STEFFENSEN Metodo de Steffensen libre de derivadas.

x = x0; hist = x0; iter = 0;
while iter < maxiter
    fx = f(x);
    den = f(x+fx) - fx;
    if abs(den) < eps, error('Denominador casi nulo.'); end
    xnew = x - fx^2/den;
    hist(end+1,1) = xnew; %#ok<AGROW>
    iter = iter + 1;
    if abs(xnew-x) < tol || abs(f(xnew)) < tol
        break;
    end
    x = xnew;
end
raiz = hist(end); ACOC = acoc(hist);
end
