function [t,y] = rk4(f, a, b, y0, N)
%RK4 Metodo de Runge-Kutta clasico de orden 4 para PVI y sistemas.

h = (b-a)/N;
t = linspace(a,b,N+1).';
y0 = y0(:);
y = zeros(N+1, numel(y0));
y(1,:) = y0.';
for k = 1:N
    tk = t(k); yk = y(k,:).';
    k1 = f(tk, yk);
    k2 = f(tk+h/2, yk+h*k1/2);
    k3 = f(tk+h/2, yk+h*k2/2);
    k4 = f(tk+h, yk+h*k3);
    y(k+1,:) = (yk + h*(k1+2*k2+2*k3+k4)/6).';
end
end
