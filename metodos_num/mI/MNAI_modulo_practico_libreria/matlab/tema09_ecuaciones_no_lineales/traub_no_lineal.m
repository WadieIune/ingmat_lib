function [raiz,iter,ACOC,hist] = traub_no_lineal(f,df,x0,tol,maxiter)
%TRAUB_NO_LINEAL Metodo de Traub/Potra-Ptak con derivada congelada.

x = x0; hist = x0; iter = 0;
while iter < maxiter
    fx = f(x); dfx = df(x);
    y = x - fx/dfx;
    xnew = y - f(y)/dfx;
    hist(end+1,1) = xnew; %#ok<AGROW>
    iter = iter + 1;
    if abs(xnew-x) < tol || abs(f(xnew)) < tol, break; end
    x = xnew;
end
raiz = hist(end); ACOC = acoc(hist);
end
