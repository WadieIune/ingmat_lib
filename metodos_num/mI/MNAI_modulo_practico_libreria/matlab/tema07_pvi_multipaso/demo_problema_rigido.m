%% DEMO_PROBLEMA_RIGIDO
clear; clc; close all;
f = @(t,y) -1000*y + 3000 - 2000*exp(-t);
dfdy = @(t,y) -1000;
yexact = @(t) 3 - 0.998*exp(-1000*t) - 2.002*exp(-t);
a=0; b=0.1; y0=0;
for N = [10 50 100]
    [te,ye] = euler_explicito(f,a,b,y0,N);
    [ti,yi] = euler_implicito(f,dfdy,a,b,y0,N,1e-12,20);
    fprintf('N=%d: err Euler exp %.3e, imp %.3e\n', N, max(abs(yexact(te)-ye)), max(abs(yexact(ti)-yi)));
end
plot(ti,yi,'o-',ti,yexact(ti),'k-'); grid on; legend('Euler implicito','exacta');
