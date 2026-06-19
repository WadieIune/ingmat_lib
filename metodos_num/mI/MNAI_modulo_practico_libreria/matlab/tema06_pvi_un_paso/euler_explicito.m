function [t,y] = euler_explicito(f, a, b, y0, N)
%EULER_EXPLICITO Metodo de Euler explicito para PVI y sistemas.

h = (b-a)/N;
t = linspace(a,b,N+1).';
y0 = y0(:);
y = zeros(N+1, numel(y0));
y(1,:) = y0.';
for k = 1:N
    yk = y(k,:).';
    y(k+1,:) = (yk + h*f(t(k), yk)).';
end
end
