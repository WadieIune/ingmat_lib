function [dfp, dfr, dfc, d2fc] = diferencias_basicas(f, x, h)
%DIFERENCIAS_BASICAS Diferencias progresiva, regresiva, central y segunda central.
%   [dfp,dfr,dfc,d2fc] = diferencias_basicas(f,x,h)

dfp = (f(x+h) - f(x))/h;
dfr = (f(x) - f(x-h))/h;
dfc = (f(x+h) - f(x-h))/(2*h);
d2fc = (f(x+h) - 2*f(x) + f(x-h))/(h^2);
end
