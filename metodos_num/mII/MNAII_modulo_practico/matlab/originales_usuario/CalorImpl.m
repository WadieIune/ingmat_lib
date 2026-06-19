function [u,x,t]=CalorImpl(alpha,ci,h1,h2,L,nx,Tmax,nt)
% Metodo implicito para la ecuacion del calor con ...
% condiciones Dirichlet
% Inicializacion
h=L/nx; x=0:h:L;
k=Tmax/nt; t=0:k:Tmax;
cix=feval(ci,x);
c1t=feval(h1,t); c2t=feval(h2,t);
u=zeros(nx+1,nt+1);
u(1,:)=c1t; u(nx+1,:)=c2t;
u(:,1)=cix';
% Por si las condiciones iniciales y de contorno ...
% no son consistentes
u(1,1)=(c1t(1)+cix(1))/2;
u(end,1)=(c2t(1)+cix(end))/2;

lambda=alpha^2*k/h^2;
dp=(1+2*lambda)*ones(nx-1,1);
ds=-lambda*ones(nx-2,1);
di=ds;
for j=2:nt+1
    d=u(2:nx,j-1);
    d(1)=d(1)+lambda*u(1,j-1);
    d(end)=d(end)+lambda*u(nx+1,j-1);
    z=Crout(dp,ds,di,d);
    u(2:nx,j)=z;
end

% [u,x,t]=CalorImpl(1,@(x)sin(pi*x),@(t)zeros(length(t),1),@(t)zeros(length(t),1),1,1/0.1,0.5,0.5/0.01);