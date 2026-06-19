function [x,y,z,s,iter,incre] = disparo_no_lineal_secante(f,a,b,alfa,beta,n,s0,s1,tol,maxiter)
%DISPARO_NO_LINEAL_SECANTE Nonlinear shooting with secant method.
% y''=f(x,y,y'), y(a)=alfa, y(b)=beta.
phi = @(s) shoot_residual(f,a,b,alfa,beta,n,s);
phi0 = phi(s0); phi1 = phi(s1);
iter = 0; incre = abs(phi1);
while incre > tol && iter < maxiter
    if abs(phi1 - phi0) < eps
        error('Secant denominator is too small.');
    end
    s = s1 - phi1*(s1-s0)/(phi1-phi0);
    s0 = s1; phi0 = phi1;
    s1 = s; phi1 = phi(s1);
    incre = abs(phi1); iter = iter+1;
end
s = s1;
[x,Y] = rk4_sistema(@(x,u)[u(2); f(x,u(1),u(2))],a,b,[alfa;s],n);
y = Y(:,1); z = Y(:,2);
end

function res = shoot_residual(f,a,b,alfa,beta,n,s)
[~,Y] = rk4_sistema(@(x,u)[u(2); f(x,u(1),u(2))],a,b,[alfa;s],n);
res = Y(end,1) - beta;
end
