function [raiz,iter,ACOC,hist] = simpson_no_lineal(f,df,x0,tol,maxiter)
%SIMPSON_NO_LINEAL Metodo multipunto por regla de Simpson.

x = x0; hist = x0; iter = 0;
while iter < maxiter
    fx = f(x); dfx = df(x);
    y = x - fx/dfx;
    den = dfx + 4*df((x+y)/2) + df(y);
    if abs(den) < eps, error('Denominador casi nulo.'); end
    xnew = x - 6*fx/den;
    hist(end+1,1) = xnew; %#ok<AGROW>
    iter = iter + 1;
    if abs(xnew-x) < tol || abs(f(xnew)) < tol, break; end
    x = xnew;
end
raiz = hist(end); ACOC = acoc(hist);
end
