function [U,x,t,lambda] = calor_explicito_dirichlet(alpha,ci,h1,h2,L,nx,Tmax,nt)
%CALOR_EXPLICITO_DIRICHLET Explicit heat scheme u_t=alpha^2 u_xx.
h=L/nx; k=Tmax/nt; x=0:h:L; t=0:k:Tmax;
lambda=alpha^2*k/h^2;
U=zeros(nx+1,nt+1);
U(:,1)=ci(x(:)); U(1,:)=h1(t); U(end,:)=h2(t);
U(1,1)=(U(1,1)+ci(0))/2; U(end,1)=(U(end,1)+ci(L))/2;
if lambda > 0.5
    warning('lambda=%g > 1/2: explicit heat scheme may be unstable.',lambda);
end
for j=1:nt
    for i=2:nx
        U(i,j+1)=(1-2*lambda)*U(i,j)+lambda*(U(i-1,j)+U(i+1,j));
    end
end
end
