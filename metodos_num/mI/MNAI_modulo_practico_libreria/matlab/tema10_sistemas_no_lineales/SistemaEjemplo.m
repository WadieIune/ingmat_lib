function [F,J] = SistemaEjemplo(X)
%SISTEMAEJEMPLO Sistema no lineal de ejemplo del tema 10.

x = X(1); y = X(2);
F = [exp(x).*exp(y) + x.*cos(y); x + y - 1];
J = [exp(x).*exp(y) + cos(y), exp(x).*exp(y) - x.*sin(y); 1, 1];
end
