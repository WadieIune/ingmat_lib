function [I, x, w] = gauss_hermite(f, n)
%GAUSS_HERMITE Aproxima int_{-inf}^inf exp(-x^2) f(x) dx.

beta = sqrt((1:n-1)'/2);
T = diag(beta,1) + diag(beta,-1);
[V,D] = eig(T);
[x,idx] = sort(diag(D));
V = V(:,idx);
w = sqrt(pi)*(V(1,:).^2)';
I = sum(w .* f(x));
end
