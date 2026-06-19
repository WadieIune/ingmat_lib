function [I, x, w] = gauss_legendre(f, a, b, n)
%GAUSS_LEGENDRE Cuadratura de Gauss-Legendre en [a,b] usando Golub-Welsch.

k = 1:n-1;
beta = k ./ sqrt(4*k.^2 - 1);
T = diag(beta,1) + diag(beta,-1);
[V,D] = eig(T);
[xi,idx] = sort(diag(D));
V = V(:,idx);
wi = 2*(V(1,:).^2)';
x = (b-a)/2*xi + (a+b)/2;
w = (b-a)/2*wi;
I = sum(w .* f(x));
end
