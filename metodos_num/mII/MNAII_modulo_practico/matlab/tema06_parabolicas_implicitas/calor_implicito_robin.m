function [U,x,t,lambda] = calor_implicito_robin(alpha,ci,left,right,L,nx,Tmax,nt)
%CALOR_IMPLICITO_ROBIN Backward Euler with first-order Robin/Neumann BC.
% left={a,b,g}, a*u(0,t)+b*u_x(0,t)=g(t). Same for right.
h=L/nx; k=Tmax/nt; x=0:h:L; t=0:k:Tmax;
lambda=alpha^2*k/h^2;
U=zeros(nx+1,nt+1); U(:,1)=ci(x(:));
N=nx+1;
for j=2:nt+1
    A=zeros(N,N); rhs=zeros(N,1);
    a0=left{1}; b0=left{2}; g0=left{3};
    a1=right{1}; b1=right{2}; g1=right{3};
    A(1,1)=a0-b0/h; A(1,2)=b0/h; rhs(1)=g0(t(j));
    for i=2:nx
        A(i,i-1)=-lambda; A(i,i)=1+2*lambda; A(i,i+1)=-lambda;
        rhs(i)=U(i,j-1);
    end
    A(N,N-1)=-b1/h; A(N,N)=a1+b1/h; rhs(N)=g1(t(j));
    U(:,j)=A\rhs;
end
end
