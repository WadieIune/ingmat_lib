function [U,x,t,lambda] = calor_explicito_matricial(alpha,ci,h1,h2,L,nx,Tmax,nt)
%CALOR_EXPLICITO_MATRICIAL Matrix implementation of the explicit heat scheme.
h=L/nx; k=Tmax/nt; x=0:h:L; t=0:k:Tmax;
lambda=alpha^2*k/h^2;
U=zeros(nx+1,nt+1);
U(:,1)=ci(x(:)); U(1,:)=h1(t); U(end,:)=h2(t);
A=diag((1-2*lambda)*ones(nx-1,1))+diag(lambda*ones(nx-2,1),1)+diag(lambda*ones(nx-2,1),-1);
for j=1:nt
    r=zeros(nx-1,1); r(1)=lambda*U(1,j); r(end)=lambda*U(end,j);
    U(2:end-1,j+1)=A*U(2:end-1,j)+r;
end
end
