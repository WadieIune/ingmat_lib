function [I, x, w] = gauss_chebyshev(f, n)
%GAUSS_CHEBYSHEV Aproxima int_{-1}^1 f(x)/sqrt(1-x^2) dx.

k = (1:n)';
x = cos((2*k-1)*pi/(2*n));
w = (pi/n) * ones(n,1);
I = sum(w .* f(x));
end
