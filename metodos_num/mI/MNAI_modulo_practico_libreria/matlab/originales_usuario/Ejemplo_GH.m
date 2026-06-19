n=4;
[ci,xi]=Coeficientes_Nodos_Gauss_Hermite(n)
fy=@(y) abs(y)
I=1/4*sum(fy(xi).*ci)
