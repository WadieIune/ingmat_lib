function [raiz,iter,hist] = biseccion(f,a,b,tol,maxiter)
%BISECCION Metodo de biseccion para f(x)=0 en [a,b].

fa = f(a); fb = f(b);
if fa*fb > 0
    error('f(a) y f(b) deben tener signos opuestos.');
end
hist = [];
for iter = 1:maxiter
    c = (a+b)/2; fc = f(c); hist(end+1,1)=c; %#ok<AGROW>
    if abs(fc) < tol || abs(b-a)/2 < tol
        raiz = c; return;
    end
    if fa*fc < 0
        b = c; fb = fc; %#ok<NASGU>
    else
        a = c; fa = fc;
    end
end
raiz = (a+b)/2;
end
