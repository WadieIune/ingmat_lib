addpath(genpath('../'));
f = @(x) (x(1)-2)^2 + (x(2)-3)^2 + exp(x(1)^2+x(2)^2);
g = @(x) [2*(x(1)-2)+2*x(1)*exp(x(1)^2+x(2)^2); 2*(x(2)-3)+2*x(2)*exp(x(1)^2+x(2)^2)];
H = @(x) [2+2*exp(x(1)^2+x(2)^2)+4*x(1)^2*exp(x(1)^2+x(2)^2), 4*x(1)*x(2)*exp(x(1)^2+x(2)^2); 4*x(1)*x(2)*exp(x(1)^2+x(2)^2), 2+2*exp(x(1)^2+x(2)^2)+4*x(2)^2*exp(x(1)^2+x(2)^2)];
[xn,fn] = optimlib.newton_nd(f,g,H,[0;0]);
[xg,fg] = optimlib.gradiente_descendente(f,g,[0;0],1e-6,200,'armijo');
disp(xn); disp(fn); disp(xg); disp(fg);
