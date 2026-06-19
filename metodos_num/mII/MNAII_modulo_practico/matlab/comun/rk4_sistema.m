function [t,Y] = rk4_sistema(f,a,b,y0,n)
%RK4_SISTEMA Classical Runge-Kutta method for systems y'=f(t,y).
h = (b-a)/n;
t = (a:h:b)';
y0 = y0(:);
Y = zeros(n+1,length(y0));
Y(1,:) = y0.';
for k = 1:n
    tk = t(k);
    yk = Y(k,:).';
    k1 = f(tk,yk);
    k2 = f(tk+h/2, yk+h*k1/2);
    k3 = f(tk+h/2, yk+h*k2/2);
    k4 = f(tk+h, yk+h*k3);
    Y(k+1,:) = (yk + h*(k1+2*k2+2*k3+k4)/6).';
end
end
