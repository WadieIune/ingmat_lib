function x = crout_tridiagonal(a,b,c,d)
%CRout_TRIDIAGONAL Solve a tridiagonal system by Crout/Thomas factorization.
%   a: main diagonal length n
%   b: upper diagonal length n-1
%   c: lower diagonal length n-1
%   d: right hand side length n

a = a(:); b = b(:); c = c(:); d = d(:);
n = length(a);
if n == 1
    x = d/a;
    return
end
if length(b) ~= n-1 || length(c) ~= n-1 || length(d) ~= n
    error('Diagonal dimensions are not compatible.');
end
ell = zeros(n,1);
u = zeros(n-1,1);
z = zeros(n,1);
ell(1) = a(1);
if abs(ell(1)) < eps
    error('Zero pivot in Crout factorization.');
end
u(1) = b(1)/ell(1);
for i = 2:n-1
    ell(i) = a(i) - c(i-1)*u(i-1);
    if abs(ell(i)) < eps
        error('Zero pivot in Crout factorization.');
    end
    u(i) = b(i)/ell(i);
end
ell(n) = a(n) - c(n-1)*u(n-1);
if abs(ell(n)) < eps
    error('Zero pivot in Crout factorization.');
end
z(1) = d(1)/ell(1);
for i = 2:n
    z(i) = (d(i) - c(i-1)*z(i-1))/ell(i);
end
x = zeros(n,1);
x(n) = z(n);
for i = n-1:-1:1
    x(i) = z(i) - u(i)*x(i+1);
end
end
