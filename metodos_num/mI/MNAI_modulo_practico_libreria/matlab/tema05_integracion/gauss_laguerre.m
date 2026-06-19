function [I, x, w] = gauss_laguerre(f, n)
%GAUSS_LAGUERRE Aproxima int_0^inf exp(-x) f(x) dx.

alpha = (2*(1:n)-1)';
beta = (1:n-1)';
T = diag(alpha) + diag(beta,1) + diag(beta,-1);
[V,D] = eig(T);
[x,idx] = sort(diag(D));
V = V(:,idx);
w = (V(1,:).^2)';
I = sum(w .* f(x));
end
