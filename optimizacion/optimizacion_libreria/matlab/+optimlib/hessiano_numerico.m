function H = hessiano_numerico(f,x,h)
%HESSIANO_NUMERICO Hessiano por diferencias centrales.
if nargin < 3 || isempty(h), h = 1e-4; end
x = x(:); n = numel(x); H = zeros(n,n); fx = f(x);
for i=1:n
    ei = zeros(n,1); ei(i)=1;
    H(i,i) = (f(x+h*ei)-2*fx+f(x-h*ei))/(h^2);
    for j=i+1:n
        ej = zeros(n,1); ej(j)=1;
        H(i,j) = (f(x+h*ei+h*ej)-f(x+h*ei-h*ej)-f(x-h*ei+h*ej)+f(x-h*ei-h*ej))/(4*h^2);
        H(j,i) = H(i,j);
    end
end
end
