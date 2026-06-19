function [t,y] = adams_moulton4(f, dfdy, a, b, y0, N, tol, maxiter)
%ADAMS_MOULTON4 Metodo AM4 implicito con Newton por paso.
%   Usa RK4 para y1,y2. dfdy puede ser [] para Jacobiano numerico.

if nargin < 7 || isempty(tol), tol = 1e-10; end
if nargin < 8 || isempty(maxiter), maxiter = 20; end
h = (b-a)/N;
t = linspace(a,b,N+1).';
y0 = y0(:); m = numel(y0);
y = zeros(N+1,m); y(1,:) = y0.';
for k = 1:2
    yk = y(k,:).'; tk = t(k);
    k1 = f(tk, yk); k2 = f(tk+h/2, yk+h*k1/2);
    k3 = f(tk+h/2, yk+h*k2/2); k4 = f(tk+h, yk+h*k3);
    y(k+1,:) = (yk + h*(k1+2*k2+2*k3+k4)/6).';
end
for k = 3:N
    fk = f(t(k), y(k,:).');
    f1 = f(t(k-1), y(k-1,:).');
    f2 = f(t(k-2), y(k-2,:).');
    x = y(k,:).';
    for it = 1:maxiter
        G = x - y(k,:).' - h/24*(f2 - 5*f1 + 19*fk + 9*f(t(k+1), x));
        if isempty(dfdy)
            J = jacobiano_numerico(@(z) z - y(k,:).' - h/24*(f2 - 5*f1 + 19*fk + 9*f(t(k+1), z)), x);
        else
            J = eye(m) - 9*h/24*dfdy(t(k+1), x);
        end
        dx = J\G;
        x = x - dx;
        if norm(dx,inf) < tol || norm(G,inf) < tol
            break;
        end
    end
    y(k+1,:) = x.';
end
end

function J = jacobiano_numerico(F, x)
fx = F(x); m = numel(x); J = zeros(m,m);
epsx = sqrt(eps)*(1+norm(x,inf));
for j = 1:m
    xp = x; xp(j) = xp(j) + epsx;
    J(:,j) = (F(xp)-fx)/epsx;
end
end
