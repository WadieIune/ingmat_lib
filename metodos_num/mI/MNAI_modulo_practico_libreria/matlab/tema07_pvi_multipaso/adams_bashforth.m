function [t,y] = adams_bashforth(f, a, b, y0, N, pasos)
%ADAMS_BASHFORTH Metodos AB2, AB3 y AB4. Inicio con RK4.
%   pasos debe ser 2, 3 o 4.

if ~ismember(pasos,[2 3 4])
    error('pasos debe ser 2, 3 o 4.');
end
h = (b-a)/N;
t = linspace(a,b,N+1).';
y0 = y0(:); m = numel(y0);
y = zeros(N+1,m); y(1,:) = y0.';
% Arranque con RK4 hasta tener suficientes valores.
for k = 1:pasos-1
    yk = y(k,:).'; tk = t(k);
    k1 = f(tk, yk);
    k2 = f(tk+h/2, yk+h*k1/2);
    k3 = f(tk+h/2, yk+h*k2/2);
    k4 = f(tk+h, yk+h*k3);
    y(k+1,:) = (yk + h*(k1+2*k2+2*k3+k4)/6).';
end
for k = pasos:N
    fk = f(t(k), y(k,:).');
    if pasos == 2
        f1 = f(t(k-1), y(k-1,:).');
        ynext = y(k,:).' + h/2*(3*fk - f1);
    elseif pasos == 3
        f1 = f(t(k-1), y(k-1,:).'); f2 = f(t(k-2), y(k-2,:).');
        ynext = y(k,:).' + h/12*(23*fk - 16*f1 + 5*f2);
    else
        f1 = f(t(k-1), y(k-1,:).'); f2 = f(t(k-2), y(k-2,:).'); f3 = f(t(k-3), y(k-3,:).');
        ynext = y(k,:).' + h/24*(55*fk - 59*f1 + 37*f2 - 9*f3);
    end
    y(k+1,:) = ynext.';
end
end
