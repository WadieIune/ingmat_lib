function [x,y,z,coef] = disparo_lineal_robin(p,q,r,a,b,left,right,n)
%DISPARO_LINEAL_ROBIN Linear shooting with general linear boundary conditions.
% left=[A B C] means A*y(a)+B*y'(a)=C. Same for right at b.
A0=left(1); B0=left(2); C0=left(3);
A1=right(1); B1=right(2); C1=right(3);
F0 = @(x,u)[u(2); p(x).*u(2)+q(x).*u(1)+r(x)];
F1 = @(x,u)[u(2); p(x).*u(2)+q(x).*u(1)];
[x,Yp] = rk4_sistema(F0,a,b,[0;0],n);
[~,YA] = rk4_sistema(F1,a,b,[1;0],n);
[~,YB] = rk4_sistema(F1,a,b,[0;1],n);
M = [A0 B0; A1*YA(end,1)+B1*YA(end,2), A1*YB(end,1)+B1*YB(end,2)];
rhs = [C0; C1 - A1*Yp(end,1) - B1*Yp(end,2)];
coef = M\rhs;
y = Yp(:,1) + coef(1)*YA(:,1) + coef(2)*YB(:,1);
z = Yp(:,2) + coef(1)*YA(:,2) + coef(2)*YB(:,2);
end
