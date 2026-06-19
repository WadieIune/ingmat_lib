function [sol,iter,ACOC,hist] = rn_sistema(F,x0,a,b,tol,maxiter)
%RN_SISTEMA Composicion tipo RN a partir de Jarratt.
%   Por defecto usa a=-1/2, b=3/2, caso de orden 6 en el tema.

if nargin < 3 || isempty(a), a = -1/2; end
if nargin < 4 || isempty(b), b = 3/2; end
x = x0(:); hist = x; iter = 0;
while iter < maxiter
    [Fx,Jx] = F(x);
    s = Jx\Fx;
    y = x - (2/3)*s;
    [~,Jy] = F(y);
    z = x - 0.5*((3*Jy - Jx)\((3*Jy + Jx)*s));
    [Fz,~] = F(z);
    xnew = z - (a*Jx + b*Jy)\Fz;
    hist(:,end+1) = xnew; %#ok<AGROW>
    iter = iter + 1;
    [Fnew,~] = F(xnew);
    if norm(xnew-x) < tol || norm(Fnew) < tol, break; end
    x = xnew;
end
sol = hist(:,end); ACOC = acoc_sistema(hist);
end
