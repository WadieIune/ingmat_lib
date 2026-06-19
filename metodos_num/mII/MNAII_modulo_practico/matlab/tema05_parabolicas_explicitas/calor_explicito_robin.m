function [U,x,t,lambda] = calor_explicito_robin(alpha,ci,left,right,L,nx,Tmax,nt)
%CALOR_EXPLICITO_ROBIN Explicit heat scheme with first-order Robin/Neumann BC.
% left={a,b,g}, a*u(0,t)+b*u_x(0,t)=g(t). Same for right.
h=L/nx; k=Tmax/nt; x=0:h:L; t=0:k:Tmax;
lambda=alpha^2*k/h^2;
U=zeros(nx+1,nt+1); U(:,1)=ci(x(:));
for j=1:nt
    U(:,j)=aplicar_robin(U(:,j),t(j),left,right,h);
    for i=2:nx
        U(i,j+1)=(1-2*lambda)*U(i,j)+lambda*(U(i-1,j)+U(i+1,j));
    end
    U(:,j+1)=aplicar_robin(U(:,j+1),t(j+1),left,right,h);
end
end

function u=aplicar_robin(u,t,left,right,h)
a=left{1}; b=left{2}; g=left{3};
if abs(a-b/h)<eps, error('Singular left Robin formula.'); end
u(1)=(g(t)-b*u(2)/h)/(a-b/h);
a=right{1}; b=right{2}; g=right{3};
if abs(a+b/h)<eps, error('Singular right Robin formula.'); end
u(end)=(g(t)+b*u(end-1)/h)/(a+b/h);
end
