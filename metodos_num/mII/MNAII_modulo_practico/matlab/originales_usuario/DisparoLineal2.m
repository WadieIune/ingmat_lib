function [x,y]=DisparoLineal2(PVI1,PVI2,a,b,n,alfa,beta)
h=(b-a)/n; % n subintervalos en [a,b]
x=a:h:b; % n+1 nodos
x=x(:);
[x,Y1]=ode45(PVI1,x,[alfa,0]');
[x,Y2]=ode45(PVI2,x,[0,1]');
mu=(beta-Y1(end,1)-Y1(end,2))/(Y1(end,1)+Y1(end,2)+alfa*(Y2(end,1)+Y2(end,2)));
lambda1=1+mu;
lambda2=alfa*mu;
y=lambda1*Y1(:,1)+lambda2*Y2(:,1);
end

% [x,y]=DisparoLineal2(@(x,u)[u(2);-2/x*u(2)+2/x^2*u(1)+sin(log(x))/x^2], ...
% @(x,v)[v(2);-2/x*v(2)+2/x^2*v(1)],1,2,10,1,2)

% En Mathematica: sol = NDSolveValue[{y''[t] == -2/t*y'[t] + 2/t^2*y[t] + 
%      Sin[Log[t]]/t^2, y[1] - y'[1] == 1, y[2] + y'[2] == 2}, 
%   y, {t, 1, 2}];
% Plot[sol[t], {t, 1, 2}]