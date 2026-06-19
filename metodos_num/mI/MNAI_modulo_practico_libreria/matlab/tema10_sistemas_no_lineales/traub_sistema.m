function [sol,iter,ACOC,hist] = traub_sistema(F,x0,tol,maxiter)
%TRAUB_SISTEMA Metodo de Traub para sistemas con Jacobiano congelado.

x = x0(:); hist = x; iter = 0;
while iter < maxiter
    [Fx,Jx] = F(x);
    y = x - Jx\Fx;
    [Fy,~] = F(y);
    xnew = y - Jx\Fy;
    hist(:,end+1) = xnew; %#ok<AGROW>
    iter = iter + 1;
    [Fnew,~] = F(xnew);
    if norm(xnew-x) < tol || norm(Fnew) < tol, break; end
    x = xnew;
end
sol = hist(:,end); ACOC = acoc_sistema(hist);
end
