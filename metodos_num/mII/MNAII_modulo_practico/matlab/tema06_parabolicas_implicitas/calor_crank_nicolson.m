function [U,x,t,lambda] = calor_crank_nicolson(alpha,ci,h1,h2,L,nx,Tmax,nt)
%CALOR_CRANK_NICOLSON Crank-Nicolson for u_t=alpha^2 u_xx.
h=L/nx; k=Tmax/nt; x=0:h:L; t=0:k:Tmax;
lambda=alpha^2*k/h^2;
U=zeros(nx+1,nt+1); U(:,1)=ci(x(:)); U(1,:)=h1(t); U(end,:)=h2(t);
dpA=(1+lambda)*ones(nx-1,1); dsA=-(lambda/2)*ones(nx-2,1); diA=dsA;
B=diag((1-lambda)*ones(nx-1,1))+diag((lambda/2)*ones(nx-2,1),1)+diag((lambda/2)*ones(nx-2,1),-1);
for j=1:nt
    rhs=B*U(2:nx,j);
    rhs(1)=rhs(1)+(lambda/2)*(U(1,j)+U(1,j+1));
    rhs(end)=rhs(end)+(lambda/2)*(U(end,j)+U(end,j+1));
    U(2:nx,j+1)=crout_tridiagonal(dpA,dsA,diA,rhs);
end
end
