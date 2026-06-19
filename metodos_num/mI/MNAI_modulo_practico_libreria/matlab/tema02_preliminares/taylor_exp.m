function [aprox, errores_iter] = taylor_exp(x, n)
%TAYLOR_EXP Aproxima exp(x) con el polinomio de McLaurin de grado n.
%   Devuelve la aproximacion y los errores iterativos relativos porcentuales.

aprox = 0;
aprox_prev = NaN;
errores_iter = zeros(n+1,1);
for k = 0:n
    aprox = aprox + x.^k/factorial(k);
    if k == 0
        errores_iter(k+1) = NaN;
    else
        errores_iter(k+1) = 100*abs(aprox - aprox_prev)/max(abs(aprox), eps);
    end
    aprox_prev = aprox;
end
end
