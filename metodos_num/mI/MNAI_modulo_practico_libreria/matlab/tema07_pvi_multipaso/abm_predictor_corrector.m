function [t,y] = abm_predictor_corrector(f, a, b, y0, N, orden)
%ABM_PREDICTOR_CORRECTOR Predictor AB y corrector AM del mismo orden.
%   orden = 2 usa AB2-AM2. orden = 4 usa AB4-AM4.

if ~ismember(orden,[2 4])
    error('orden debe ser 2 o 4.');
end
h = (b-a)/N;
t = linspace(a,b,N+1).';
y0 = y0(:); m = numel(y0);
y = zeros(N+1,m); y(1,:) = y0.';
arranque = orden-1;
for k = 1:arranque
    yk = y(k,:).'; tk = t(k);
    k1 = f(tk, yk); k2 = f(tk+h/2, yk+h*k1/2);
    k3 = f(tk+h/2, yk+h*k2/2); k4 = f(tk+h, yk+h*k3);
    y(k+1,:) = (yk + h*(k1+2*k2+2*k3+k4)/6).';
end
for k = orden:N
    fk = f(t(k), y(k,:).');
    if orden == 2
        f1 = f(t(k-1), y(k-1,:).');
        yp = y(k,:).' + h/2*(3*fk - f1);
        ynext = y(k,:).' + h/2*(f(t(k+1), yp) + fk);
    else
        f1 = f(t(k-1), y(k-1,:).'); f2 = f(t(k-2), y(k-2,:).'); f3 = f(t(k-3), y(k-3,:).');
        yp = y(k,:).' + h/24*(55*fk - 59*f1 + 37*f2 - 9*f3);
        ynext = y(k,:).' + h/24*(f2 - 5*f1 + 19*fk + 9*f(t(k+1), yp));
    end
    y(k+1,:) = ynext.';
end
end
