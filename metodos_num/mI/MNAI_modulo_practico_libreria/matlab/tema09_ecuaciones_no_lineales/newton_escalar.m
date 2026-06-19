function [raiz,iter,ACOC,hist] = newton_escalar(f,df,x0,tol,maxiter)
%NEWTON_ESCALAR Metodo de Newton para ecuaciones no lineales.

hist = x0; iter = 0; x = x0;
while iter < maxiter
    dfx = df(x);
    if abs(dfx) < eps, error('Derivada casi nula.'); end
    xnew = x - f(x)/dfx;
    hist(end+1,1) = xnew; %#ok<AGROW>
    iter = iter + 1;
    if abs(xnew-x) < tol || abs(f(xnew)) < tol
        break;
    end
    x = xnew;
end
raiz = hist(end); ACOC = acoc(hist);
end
