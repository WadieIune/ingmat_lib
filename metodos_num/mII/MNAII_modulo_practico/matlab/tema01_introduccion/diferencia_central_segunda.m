function d2 = diferencia_central_segunda(f,x,h)
%DIFERENCIA_CENTRAL_SEGUNDA Approximation f''(x) with order O(h^2).
d2 = (f(x+h) - 2*f(x) + f(x-h))/h^2;
end
