function [coef, tabla] = newton_divididas(xi, fi)
%NEWTON_DIVIDIDAS Coeficientes de Newton por diferencias divididas.
%   [coef, tabla] = newton_divididas(xi, fi)

xi = xi(:); fi = fi(:);
n = numel(xi);
if numel(unique(xi)) ~= n
    error('Los nodos xi deben ser distintos para Newton clasico.');
end
tabla = zeros(n,n);
tabla(:,1) = fi;
for j = 2:n
    for i = 1:n-j+1
        tabla(i,j) = (tabla(i+1,j-1) - tabla(i,j-1))/(xi(i+j-1) - xi(i));
    end
end
coef = tabla(1,1:n).';
end
