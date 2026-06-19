function [U,x,t] = parabolica_explicita_conveccion_reaccion(ci,h1,h2,L,nx,Tmax,nt,a,b,c,s)
%PARABOLICA_EXPLICITA_CONVECCION_REACCION u_t=a u_xx + b u_x + c u + s.
% a,b,c,s are functions of (x,t). Dirichlet boundaries h1,h2.
h=L/nx; k=Tmax/nt; x=0:h:L; t=0:k:Tmax;
U=zeros(nx+1,nt+1); U(:,1)=ci(x(:)); U(1,:)=h1(t); U(end,:)=h2(t);
for j=1:nt
    tj=t(j);
    for i=2:nx
        xi=x(i);
        uxx=(U(i+1,j)-2*U(i,j)+U(i-1,j))/h^2;
        ux=(U(i+1,j)-U(i-1,j))/(2*h);
        U(i,j+1)=U(i,j)+k*(a(xi,tj)*uxx+b(xi,tj)*ux+c(xi,tj)*U(i,j)+s(xi,tj));
    end
end
end
