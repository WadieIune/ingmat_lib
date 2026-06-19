function [u,x,t]=CalorExplMatricial(alpha,ci,h1,h2,L,nx,Tmax,nt)
% Metodo explicito para la ecuacion del calor con ...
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
% Condicion de estabilidad / convergencia
lambda=k*alpha^2/h^2;
A=diag((1-2*lambda)*ones(1,nx-1))+diag(lambda*ones(1,nx-2),1) ...
    +diag(lambda*ones(1,nx-2),-1);
if lambda >1/2
    disp('No se cumple el criterio de convergencia')
else
    disp('sin problema')
end
r=zeros(nx-1,1);
for j=1:nt
    r(1)=lambda*c1t(j+1);
    r(end)=lambda*c2t(j+1);
    u(2:end-1,j+1)=A*u(2:end-1,j)+r;
end
end

% [u,x,t]=CalorExplMatricial(1,@(x)sin(pi*x),@(t)zeros(length(t),1),@(t)zeros(length(t),1),1,1/0.1,0.03,0.03/0.0025);