function [t,y] = euler_implicito(f, dfdy, a, b, y0, N, tol, maxiter)
%EULER_IMPLICITO Euler hacia atras con Newton por paso.
%   dfdy puede ser [] para aproximar el Jacobiano por diferencias finitas.

if nargin < 7 || isempty(tol), tol = 1e-10; end
if nargin < 8 || isempty(maxiter), maxiter = 20; end
h = (b-a)/N;
t = linspace(a,b,N+1).';
y0 = y0(:);
m = numel(y0);
y = zeros(N+1,m);
y(1,:) = y0.';
for k = 1:N
    yprev = y(k,:).';
    x = yprev;
    for it = 1:maxiter
        G = x - yprev - h*f(t(k+1), x);
        if isempty(dfdy)
            J = jacobiano_numerico(@(z) z - yprev - h*f(t(k+1), z), x);
        else
            J = eye(m) - h*dfdy(t(k+1), x);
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
fx = F(x);
m = numel(x);
J = zeros(m,m);
epsx = sqrt(eps)*(1+norm(x,inf));
for j = 1:m
    xp = x; xp(j) = xp(j) + epsx;
    J(:,j) = (F(xp)-fx)/epsx;
end
end
