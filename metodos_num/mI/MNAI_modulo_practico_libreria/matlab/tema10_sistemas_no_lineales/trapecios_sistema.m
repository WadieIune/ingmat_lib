function [sol,iter,ACOC,hist] = trapecios_sistema(F,x0,tol,maxiter)
%TRAPECIOS_SISTEMA Extension multidimensional del metodo de trapecios.

x = x0(:); hist = x; iter = 0;
while iter < maxiter
    [Fx,Jx] = F(x);
    y = x - Jx\Fx;
    [~,Jy] = F(y);
    xnew = x - 2*((Jx+Jy)\Fx);
    hist(:,end+1) = xnew; %#ok<AGROW>
    iter = iter + 1;
    [Fnew,~] = F(xnew);
    if norm(xnew-x) < tol || norm(Fnew) < tol, break; end
    x = xnew;
end
sol = hist(:,end); ACOC = acoc_sistema(hist);
end
