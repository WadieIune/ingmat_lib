function yq = lagrange_evalua(xi, fi, xq)
%LAGRANGE_EVALUA Evalua el polinomio interpolador de Lagrange.

xi = xi(:); fi = fi(:);
n = numel(xi);
if numel(unique(xi)) ~= n
    error('Los nodos xi deben ser distintos.');
end
yq = zeros(size(xq));
for i = 1:n
    Li = ones(size(xq));
    for j = 1:n
        if j ~= i
            Li = Li .* (xq - xi(j)) ./ (xi(i) - xi(j));
        end
    end
    yq = yq + fi(i)*Li;
end
end
