function [yq, z, coef, Q] = hermite_evalua(xi, fi, dfi, xq)
%HERMITE_EVALUA Interpolacion de Hermite en forma de Newton.
%   xi, fi y dfi contienen nodos, valores y derivadas.

xi = xi(:); fi = fi(:); dfi = dfi(:);
n = numel(xi);
if numel(fi) ~= n || numel(dfi) ~= n
    error('xi, fi y dfi deben tener la misma longitud.');
end
m = 2*n;
z = zeros(m,1);
Q = zeros(m,m);
for i = 1:n
    z(2*i-1) = xi(i);
    z(2*i) = xi(i);
    Q(2*i-1,1) = fi(i);
    Q(2*i,1) = fi(i);
    Q(2*i,2) = dfi(i);
    if i == 1
        Q(2*i-1,2) = dfi(i);
    else
        Q(2*i-1,2) = (Q(2*i-1,1) - Q(2*i-2,1))/(z(2*i-1) - z(2*i-2));
    end
end
for j = 3:m
    for i = j:m
        Q(i,j) = (Q(i,j-1) - Q(i-1,j-1))/(z(i) - z(i-j+1));
    end
end
coef = diag(Q);
yq = coef(end) * ones(size(xq));
for k = m-1:-1:1
    yq = coef(k) + (xq - z(k)).*yq;
end
end
