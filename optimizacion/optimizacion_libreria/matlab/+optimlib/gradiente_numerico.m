function g = gradiente_numerico(f,x,h)
%GRADIENTE_NUMERICO Gradiente por diferencias centrales.
if nargin < 3 || isempty(h), h = 1e-6; end
x = x(:); n = numel(x); g = zeros(n,1);
for i=1:n
    e = zeros(n,1); e(i)=1;
    g(i) = (f(x+h*e)-f(x-h*e))/(2*h);
end
end
