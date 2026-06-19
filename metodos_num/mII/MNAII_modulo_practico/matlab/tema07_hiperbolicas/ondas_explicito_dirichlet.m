function [U,x,t,lambda] = ondas_explicito_dirichlet(alpha,CI1,CI2,CC1,CC2,a,b,nx,Tmax,nt)
%ONDAS_EXPLICITO_DIRICHLET Explicit scheme for u_tt=alpha^2 u_xx.
h=(b-a)/nx; k=Tmax/nt; x=(a:h:b)'; t=0:k:Tmax;
lambda=alpha*k/h; lambda2=lambda^2;
U=zeros(nx+1,nt+1);
fx=CI1(x); gx=CI2(x);
U(:,1)=fx; U(1,:)=CC1(t); U(end,:)=CC2(t);
if lambda>1, warning('lambda=%g > 1: wave explicit scheme may be unstable.',lambda); end
for i=2:nx
    U(i,2)=(1-lambda2)*fx(i)+lambda2/2*(fx(i+1)+fx(i-1))+k*gx(i);
end
for j=2:nt
    for i=2:nx
        U(i,j+1)=2*(1-lambda2)*U(i,j)+lambda2*(U(i+1,j)+U(i-1,j))-U(i,j-1);
    end
end
end
