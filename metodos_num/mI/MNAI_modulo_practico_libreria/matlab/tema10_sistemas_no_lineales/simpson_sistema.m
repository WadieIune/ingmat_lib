function [sol,iter,ACOC,hist] = simpson_sistema(F,x0,tol,maxiter)
%SIMPSON_SISTEMA Extension multidimensional del metodo de Simpson.

x = x0(:); hist = x; iter = 0;
while iter < maxiter
    [Fx,Jx] = F(x);
    y = x - Jx\Fx;
    medio = (x+y)/2;
    [~,Jm] = F(medio);
    [~,Jy] = F(y);
    xnew = x - 6*((Jx + 4*Jm + Jy)\Fx);
    hist(:,end+1) = xnew; %#ok<AGROW>
    iter = iter + 1;
    [Fnew,~] = F(xnew);
    if norm(xnew-x) < tol || norm(Fnew) < tol, break; end
    x = xnew;
end
sol = hist(:,end); ACOC = acoc_sistema(hist);
end
