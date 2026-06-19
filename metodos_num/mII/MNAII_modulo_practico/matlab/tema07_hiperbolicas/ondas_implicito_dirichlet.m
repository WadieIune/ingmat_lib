function [U,x,t,lambda] = ondas_implicito_dirichlet(alpha,CI1,CI2,CC1,CC2,a,b,nx,Tmax,nt)
%ONDAS_IMPLICITO_DIRICHLET Implicit scheme for u_tt=alpha^2 u_xx.
h=(b-a)/nx; k=Tmax/nt; x=(a:h:b)'; t=0:k:Tmax;
lambda=alpha*k/h; lambda2=lambda^2;
U=zeros(nx+1,nt+1); fx=CI1(x); gx=CI2(x);
U(:,1)=fx; U(1,:)=CC1(t); U(end,:)=CC2(t);
for i=2:nx
    U(i,2)=(1-lambda2)*fx(i)+lambda2/2*(fx(i+1)+fx(i-1))+k*gx(i);
end
dpa=(1+lambda2)*ones(nx-1,1); dsa=-lambda2/2*ones(nx-2,1); dia=dsa;
B=diag(-(1+lambda2)*ones(nx-1,1))+diag(lambda2/2*ones(nx-2,1),1)+diag(lambda2/2*ones(nx-2,1),-1);
for j=2:nt
    rhs=2*U(2:nx,j)+B*U(2:nx,j-1);
    U(2:nx,j+1)=crout_tridiagonal(dpa,dsa,dia,rhs);
end
end
