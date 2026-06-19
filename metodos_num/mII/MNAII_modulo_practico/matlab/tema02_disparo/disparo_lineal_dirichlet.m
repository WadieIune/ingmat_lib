function [x,y,z,C] = disparo_lineal_dirichlet(p,q,r,a,b,alfa,beta,n)
%DISPARO_LINEAL_DIRICHLET Linear shooting for y''=p y' + q y + r.
PVI1 = @(x,u)[u(2); p(x).*u(2) + q(x).*u(1) + r(x)];
PVI2 = @(x,u)[u(2); p(x).*u(2) + q(x).*u(1)];
[x,Y1] = rk4_sistema(PVI1,a,b,[alfa;0],n);
[~,Y2] = rk4_sistema(PVI2,a,b,[0;1],n);
C = (beta - Y1(end,1))/Y2(end,1);
y = Y1(:,1) + C*Y2(:,1);
z = Y1(:,2) + C*Y2(:,2);
end
