function [t,y] = heun(f, a, b, y0, N)
%HEUN Metodo predictor-corrector de Heun.

h = (b-a)/N;
t = linspace(a,b,N+1).';
y0 = y0(:);
y = zeros(N+1, numel(y0));
y(1,:) = y0.';
for k = 1:N
    yk = y(k,:).';
    k1 = f(t(k), yk);
    k2 = f(t(k+1), yk + h*k1);
    y(k+1,:) = (yk + h*(k1+k2)/2).';
end
end
