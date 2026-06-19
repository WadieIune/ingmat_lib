function p = orden_aproximado(valores)
%ORDEN_APROXIMADO Estimate p from three consecutive refinements.
% valores(k) approximates the same quantity with h, h/2, h/4, ...
valores = valores(:);
if length(valores) < 3
    error('At least three approximations are required.');
end
num = abs(valores(1:end-2) - valores(2:end-1));
den = abs(valores(2:end-1) - valores(3:end));
p = log(num./den)/log(2);
end
