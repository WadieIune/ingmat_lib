function [sol,iter,ACOC,hist] = jarratt_sistema(F,x0,tol,maxiter)
%JARRATT_SISTEMA Metodo de Jarratt para sistemas no lineales.

x = x0(:); hist = x; iter = 0;
while iter < maxiter
    [Fx,Jx] = F(x);
    y = x - (2/3)*(Jx\Fx);
    [~,Jy] = F(y);
    s = Jx\Fx;
    xnew = x - 0.5*((3*Jy - Jx)\((3*Jy + Jx)*s));
    hist(:,end+1) = xnew; %#ok<AGROW>
    iter = iter + 1;
    [Fnew,~] = F(xnew);
    if norm(xnew-x) < tol || norm(Fnew) < tol, break; end
    x = xnew;
end
sol = hist(:,end); ACOC = acoc_sistema(hist);
end
