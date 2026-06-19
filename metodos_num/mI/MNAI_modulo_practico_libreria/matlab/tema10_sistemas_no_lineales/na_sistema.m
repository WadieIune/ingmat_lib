function [sol,iter,ACOC,hist] = na_sistema(F,x0,signo,tol,maxiter)
%NA_SISTEMA Composicion Golden Ratio + Newton con Jacobiano congelado.

if nargin < 3 || isempty(signo), signo = 1; end
a = (-1 + signo*sqrt(5))/2;
b = (3 + signo*sqrt(5))/2;
x = x0(:); hist = x; iter = 0;
while iter < maxiter
    [Fx,Jx] = F(x);
    y = x - a*(Jx\Fx);
    [Fy,~] = F(y);
    z = x - b*(Jx\Fy);
    [Fz,~] = F(z);
    xnew = z - Jx\Fz;
    hist(:,end+1) = xnew; %#ok<AGROW>
    iter = iter + 1;
    [Fnew,~] = F(xnew);
    if norm(xnew-x) < tol || norm(Fnew) < tol, break; end
    x = xnew;
end
sol = hist(:,end); ACOC = acoc_sistema(hist);
end
