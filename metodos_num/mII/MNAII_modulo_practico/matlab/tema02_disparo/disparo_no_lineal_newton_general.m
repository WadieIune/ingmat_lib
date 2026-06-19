function [x,y,z,s,iter,incre] = disparo_no_lineal_newton_general(f,fy,fz,a,b,left,right,n,s0,tol,maxiter)
%DISPARO_NO_LINEAL_NEWTON_GENERAL Nonlinear shooting with linear boundary conditions.
% left=[A B C], right=[A B C]. Unknown parameter s is y(a) if B~=0,
% otherwise it is y'(a).
A0=left(1); B0=left(2); C0=left(3);
A1=right(1); B1=right(2); C1=right(3);
s = s0; iter=0; incre=tol+1;
while incre > tol && iter < maxiter
    if abs(B0) > eps
        ya = s; za = (C0-A0*s)/B0; vya = 1; vza = -A0/B0;
    else
        ya = C0/A0; za = s; vya = 0; vza = 1;
    end
    F = @(x,U)[U(2); f(x,U(1),U(2)); U(4); fy(x,U(1),U(2))*U(3)+fz(x,U(1),U(2))*U(4)];
    [~,Y] = rk4_sistema(F,a,b,[ya;za;vya;vza],n);
    phi = A1*Y(end,1)+B1*Y(end,2)-C1;
    dphi = A1*Y(end,3)+B1*Y(end,4);
    if abs(dphi) < eps
        error('Newton derivative is too small.');
    end
    snew = s - phi/dphi;
    incre = abs(snew-s); s=snew; iter=iter+1;
end
if abs(B0) > eps
    ya = s; za = (C0-A0*s)/B0;
else
    ya = C0/A0; za = s;
end
[x,Y] = rk4_sistema(@(x,u)[u(2); f(x,u(1),u(2))],a,b,[ya;za],n);
y=Y(:,1); z=Y(:,2);
end
