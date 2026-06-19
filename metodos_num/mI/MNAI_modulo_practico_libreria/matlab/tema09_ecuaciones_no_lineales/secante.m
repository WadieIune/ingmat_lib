function [raiz,iter,ACOC,hist] = secante(f,x0,x1,tol,maxiter)
%SECANTE Metodo de la secante.

hist = [x0; x1]; iter = 0;
while iter < maxiter
    f0 = f(x0); f1 = f(x1);
    den = f1 - f0;
    if abs(den) < eps, error('Denominador casi nulo.'); end
    x2 = x1 - f1*(x1-x0)/den;
    hist(end+1,1) = x2; %#ok<AGROW>
    iter = iter + 1;
    if abs(x2-x1) < tol || abs(f(x2)) < tol
        break;
    end
    x0 = x1; x1 = x2;
end
raiz = hist(end); ACOC = acoc(hist);
end
