function [raiz,iter,ACOC,hist] = king(f,df,x0,beta,tol,maxiter)
%KING Familia de King. beta=0 corresponde al metodo de Ostrowski.

x = x0; hist = x0; iter = 0;
while iter < maxiter
    fx = f(x); dfx = df(x);
    y = x - fx/dfx;
    fy = f(y);
    denom = fx + (beta - 2)*fy;
    if abs(denom) < eps, error('Denominador casi nulo.'); end
    xnew = y - ((fx + beta*fy)/denom) * fy/dfx;
    hist(end+1,1) = xnew; %#ok<AGROW>
    iter = iter + 1;
    if abs(xnew-x) < tol || abs(f(xnew)) < tol, break; end
    x = xnew;
end
raiz = hist(end); ACOC = acoc(hist);
end
