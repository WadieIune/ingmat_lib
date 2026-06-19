function [U,x,t,lambda] = calor_implicito_dirichlet(alpha,ci,h1,h2,L,nx,Tmax,nt)
%CALOR_IMPLICITO_DIRICHLET Backward Euler for u_t=alpha^2 u_xx.
h=L/nx; k=Tmax/nt; x=0:h:L; t=0:k:Tmax;
lambda=alpha^2*k/h^2;
U=zeros(nx+1,nt+1); U(:,1)=ci(x(:)); U(1,:)=h1(t); U(end,:)=h2(t);
dp=(1+2*lambda)*ones(nx-1,1); ds=-lambda*ones(nx-2,1); di=ds;
for j=2:nt+1
    rhs=U(2:nx,j-1);
    rhs(1)=rhs(1)+lambda*U(1,j);
    rhs(end)=rhs(end)+lambda*U(end,j);
    U(2:nx,j)=crout_tridiagonal(dp,ds,di,rhs);
end
end
