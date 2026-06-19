function [xopt,fopt,info] = busqueda_fibonacci(f,a,b,tol)
%BUSQUEDA_FIBONACCI Minimiza f unimodal en [a,b].
if nargin < 4 || isempty(tol), tol = 1e-6; end
F = [1 1];
while F(end) < (b-a)/tol
    F(end+1) = F(end) + F(end-1); %#ok<AGROW>
end
N = numel(F); hist = zeros(max(N-2,1),4);
w = (F(N-1)/F(N))*(b-a); xa = b-w; xb = a+w;
fa = f(xa); fb = f(xb); kreal = 0;
for k=1:N-2
    kreal = k; hist(k,:) = [a xa xb b];
    if fa > fb
        a = xa; xa = xb; fa = fb;
        xb = a + (F(N-k-1)/F(N-k))*(b-a); fb = f(xb);
    else
        b = xb; xb = xa; fb = fa;
        xa = b - (F(N-k-1)/F(N-k))*(b-a); fa = f(xa);
    end
    if (b-a) <= tol, break; end
end
xopt = (a+b)/2; fopt = f(xopt);
info.iter = kreal; info.intervalo = [a b]; info.F = F; info.historial = hist(1:kreal,:);
end
