function [xopt,zopt,info] = simplex_tablas(c,A,b,maximizar,tol,maxIter)
%SIMPLEX_TABLAS Simplex para Ax<=b, x>=0 mediante tablas.
% Si maximizar=false resuelve min c'*x transformando a max (-c)'*x.
if nargin < 4 || isempty(maximizar), maximizar = false; end
if nargin < 5 || isempty(tol), tol = 1e-10; end
if nargin < 6 || isempty(maxIter), maxIter = 1000; end
c = c(:)'; b = b(:); [m,n] = size(A);
for i=1:m
    if b(i) < 0, A(i,:) = -A(i,:); b(i) = -b(i); end
end
obj = c; if ~maximizar, obj = -c; end
T = [A eye(m) b; -obj zeros(1,m) 0];
basis = n+(1:m); hist = cell(maxIter,1); status = 'optimo';
for it=1:maxIter
    hist{it} = T;
    [minval,q] = min(T(end,1:end-1));
    if minval >= -tol, break; end
    col = T(1:m,q);
    if all(col <= tol), status = 'no_acotado'; break; end
    ratios = inf(m,1); pos = col > tol; ratios(pos) = T(pos,end)./col(pos);
    [~,p] = min(ratios);
    T(p,:) = T(p,:)/T(p,q);
    for r=1:m+1
        if r ~= p, T(r,:) = T(r,:) - T(r,q)*T(p,:); end
    end
    basis(p) = q;
end
xfull = zeros(n+m,1); xfull(basis) = T(1:m,end); xopt = xfull(1:n);
zopt = c*xopt;
info.iter = it; info.status = status; info.tabla = T; info.base = basis; info.historial = hist(1:it);
end
