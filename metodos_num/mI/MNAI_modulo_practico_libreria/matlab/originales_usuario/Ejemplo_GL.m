n=3;
[ci,xi]=Coeficientes_Nodos_Gauss_Laguerre(n)
fy=@(y) sin(y/10)
I=1/10*sum(fy(xi).*ci)

%%
f=@(x)exp(-10*x).*sin(x);
Exacta=integral(f,0,Inf)

%%
Error=abs(Exacta-I)

