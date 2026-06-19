function S = spline_cubico_sujeto(x, y, dy0, dyn)
%SPLINE_CUBICO_SUJETO Spline cubico con derivadas fijadas en los extremos.

x = x(:); y = y(:);
n = numel(x) - 1;
if n < 1 || numel(y) ~= n+1
    error('x e y deben tener la misma longitud y al menos dos puntos.');
end
if any(diff(x) <= 0)
    error('Los nodos x deben estar estrictamente ordenados.');
end
h = diff(x);
A = zeros(n+1,n+1);
rhs = zeros(n+1,1);
A(1,1) = 2*h(1); A(1,2) = h(1);
rhs(1) = 3*((y(2)-y(1))/h(1) - dy0);
A(end,end-1) = h(end); A(end,end) = 2*h(end);
rhs(end) = 3*(dyn - (y(end)-y(end-1))/h(end));
for i = 2:n
    A(i,i-1) = h(i-1);
    A(i,i) = 2*(h(i-1)+h(i));
    A(i,i+1) = h(i);
    rhs(i) = 3*((y(i+1)-y(i))/h(i) - (y(i)-y(i-1))/h(i-1));
end
c = A\rhs;
a = y(1:n);
b = zeros(n,1); d = zeros(n,1);
for i = 1:n
    b(i) = (y(i+1)-y(i))/h(i) - h(i)*(2*c(i)+c(i+1))/3;
    d(i) = (c(i+1)-c(i))/(3*h(i));
end
S = struct('tipo','sujeto','x',x,'a',a,'b',b,'c',c(1:n),'d',d);
end
