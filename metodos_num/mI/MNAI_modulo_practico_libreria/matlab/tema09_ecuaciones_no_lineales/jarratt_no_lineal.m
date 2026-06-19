function [raiz,iter,ACOC,hist] = jarratt_no_lineal(f,df,x0,tol,maxiter)
%JARRATT_NO_LINEAL Metodo de Jarratt escalar de orden 4.

x = x0; hist = x0; iter = 0;
while iter < maxiter
    fx = f(x); dfx = df(x);
    y = x - (2/3)*fx/dfx;
    dfy = df(y);
    den = 3*dfy - dfx;
    if abs(den) < eps, error('Denominador casi nulo.'); end
    xnew = x - 0.5*((3*dfy + dfx)/den)*(fx/dfx);
    hist(end+1,1) = xnew; %#ok<AGROW>
    iter = iter + 1;
    if abs(xnew-x) < tol || abs(f(xnew)) < tol, break; end
    x = xnew;
end
raiz = hist(end); ACOC = acoc(hist);
end
