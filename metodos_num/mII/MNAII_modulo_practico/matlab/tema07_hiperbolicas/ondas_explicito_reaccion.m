function [U,x,t] = ondas_explicito_reaccion(alpha,react,source,CI1,CI2,CC1,CC2,a,b,nx,Tmax,nt)
%ONDAS_EXPLICITO_REACCION Explicit scheme for u_tt=alpha^2 u_xx+react(x,t)u+source(x,t).
h=(b-a)/nx; k=Tmax/nt; x=(a:h:b)'; t=0:k:Tmax; lambda2=(alpha*k/h)^2;
U=zeros(nx+1,nt+1); fx=CI1(x); gx=CI2(x);
U(:,1)=fx; U(1,:)=CC1(t); U(end,:)=CC2(t);
for i=2:nx
    fxx=(fx(i+1)-2*fx(i)+fx(i-1))/h^2;
    U(i,2)=fx(i)+k*gx(i)+0.5*k^2*(alpha^2*fxx+react(x(i),0)*fx(i)+source(x(i),0));
end
for j=2:nt
    tj=t(j);
    for i=2:nx
        U(i,j+1)=2*U(i,j)-U(i,j-1)+lambda2*(U(i+1,j)-2*U(i,j)+U(i-1,j)) ...
                 + k^2*(react(x(i),tj)*U(i,j)+source(x(i),tj));
    end
end
end
