%% DEMO_PVI_UN_PASO
clear; clc; close all;
f = @(t,y) (1-2*t).*y;
yexact = @(t) exp(1/4 - (1/2 - t).^2);
a=0; b=3; y0=1;
Ns = [8 16 32 64];
for N = Ns
    [tE,yE] = euler_explicito(f,a,b,y0,N);
    [tH,yH] = heun(f,a,b,y0,N);
    [tR,yR] = rk4(f,a,b,y0,N);
    fprintf('N=%d: err Euler %.3e, Heun %.3e, RK4 %.3e\n', N, ...
        max(abs(yexact(tE)-yE)), max(abs(yexact(tH)-yH)), max(abs(yexact(tR)-yR)));
end
[t,y] = rk4(f,a,b,y0,32);
plot(t,y,'o-',t,yexact(t),'k-'); grid on;
legend('RK4','exacta'); xlabel('t'); ylabel('y(t)');
