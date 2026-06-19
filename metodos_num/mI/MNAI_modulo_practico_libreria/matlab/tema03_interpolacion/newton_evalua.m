function yq = newton_evalua(coef, xi, xq)
%NEWTON_EVALUA Evalua un polinomio de Newton con Horner generalizado.

coef = coef(:); xi = xi(:);
yq = coef(end) * ones(size(xq));
for k = numel(coef)-1:-1:1
    yq = coef(k) + (xq - xi(k)).*yq;
end
end
