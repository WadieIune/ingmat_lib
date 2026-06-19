function I = simpson_compuesto(f, a, b, n)
%SIMPSON_COMPUESTO Regla compuesta de Simpson 1/3. n debe ser par.

if mod(n,2) ~= 0
    error('Simpson compuesto requiere n par.');
end
h = (b-a)/n;
x = a:h:b;
pesos = ones(1,n+1);
pesos(2:2:n) = 4;
pesos(3:2:n-1) = 2;
I = h/3 * sum(pesos .* f(x));
end
