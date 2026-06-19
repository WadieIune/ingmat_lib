function I = punto_medio_compuesto(f, a, b, n)
%PUNTO_MEDIO_COMPUESTO Regla compuesta de punto medio con n subintervalos.

h = (b-a)/n;
xm = a + h/2 : h : b - h/2;
I = h * sum(f(xm));
end
