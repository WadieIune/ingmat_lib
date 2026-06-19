function [U,x,t,lambda] = ftcs_adveccion(c,ci,bc_left,bc_right,L,nx,Tmax,nt)
%FTCS_ADVECCION Central-space explicit-time scheme for u_t + c u_x = 0.
% Included for comparison; it is generally unstable for pure advection.
h=L/nx; k=Tmax/nt; x=0:h:L; t=0:k:Tmax;
lambda=c*k/h;
U=zeros(nx+1,nt+1);
U(:,1)=ci(x(:)); U(1,:)=bc_left(t); U(end,:)=bc_right(t);
for j=1:nt
    for i=2:nx
        U(i,j+1)=U(i,j)-0.5*lambda*(U(i+1,j)-U(i-1,j));
    end
end
end
