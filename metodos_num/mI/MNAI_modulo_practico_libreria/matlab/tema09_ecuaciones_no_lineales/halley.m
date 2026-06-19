function [raiz,iter,ACOC,hist] = halley(f,df,d2f,x0,tol,maxiter)
%HALLEY Metodo de Halley de orden cubico.

x = x0; hist = x0; iter = 0;
while iter < maxiter
    fx=f(x); dfx=df(x); d2fx=d2f(x);
    L = fx*d2fx/(dfx^2);
    xnew = x - (fx/dfx)*(1 + L/(2-L));
    hist(end+1,1) = xnew; %#ok<AGROW>
    iter = iter + 1;
    if abs(xnew-x) < tol || abs(f(xnew)) < tol, break; end
    x = xnew;
end
raiz = hist(end); ACOC = acoc(hist);
end
