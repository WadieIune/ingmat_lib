function [x,y,z,s,iter,incre] = disparo_no_lineal_newton(f,fy,fz,a,b,alfa,beta,n,s0,tol,maxiter)
%DISPARO_NO_LINEAL_NEWTON Nonlinear shooting with Newton and sensitivities.
% y''=f(x,y,y'), y(a)=alfa, y(b)=beta.
s = s0; iter = 0; incre = tol+1;
while incre > tol && iter < maxiter
    F = @(x,U)[U(2); f(x,U(1),U(2)); U(4); fy(x,U(1),U(2))*U(3)+fz(x,U(1),U(2))*U(4)];
    [~,Y] = rk4_sistema(F,a,b,[alfa;s;0;1],n);
    phi = Y(end,1) - beta;
    dphi = Y(end,3);
    if abs(dphi) < eps
        error('Newton derivative is too small.');
    end
    snew = s - phi/dphi;
    incre = abs(snew-s);
    s = snew;
    iter = iter+1;
end
[x,Y] = rk4_sistema(@(x,u)[u(2); f(x,u(1),u(2))],a,b,[alfa;s],n);
y = Y(:,1); z = Y(:,2);
end
