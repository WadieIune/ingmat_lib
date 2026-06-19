function yf=newton(xf,x,y)
% punto xf numérico o simbólico. Nodos x. 
% Función anónima y.
% Puedes tener los coeficientes sin fracción mediante vpa.
m=length(x);
[~,v]=difdiv(x,y);
yf=v(1);
for i=2:m
    yf=yf+v(i)*prod(xf-x(1:i-1));
end
end
