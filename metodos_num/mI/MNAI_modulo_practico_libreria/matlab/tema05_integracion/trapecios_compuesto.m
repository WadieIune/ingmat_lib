function I = trapecios_compuesto(f, a, b, n)
%TRAPECIOS_COMPUESTO Regla compuesta de trapecios.

h = (b-a)/n;
x = a:h:b;
pesos = [1, 2*ones(1,n-1), 1];
I = h/2 * sum(pesos .* f(x));
end
