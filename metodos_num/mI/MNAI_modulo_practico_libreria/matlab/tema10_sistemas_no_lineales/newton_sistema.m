function [sol,iter,ACOC,hist] = newton_sistema(F,x0,tol,maxiter)
%NEWTON_SISTEMA Newton para F(X)=0. F debe devolver [Fx,Jx].

x0 = x0(:); hist = x0; iter = 0;
[Fx,Jx] = F(x0);
while iter < maxiter
    s = Jx\Fx;
    x = x0 - s;
    hist(:,end+1) = x; %#ok<AGROW>
    iter = iter + 1;
    [Fx,Jx] = F(x);
    if norm(x-x0) < tol || norm(Fx) < tol
        break;
    end
    x0 = x;
end
sol = hist(:,end); ACOC = acoc_sistema(hist);
end
