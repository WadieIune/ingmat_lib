function [U,x,t,lambda] = lax_friedrichs(c,ci,bc_left,bc_right,L,nx,Tmax,nt)
%LAX_FRIEDRICHS Solve u_t + c u_x = 0 on [0,L] with Dirichlet boundaries.
h=L/nx; k=Tmax/nt; x=0:h:L; t=0:k:Tmax;
lambda=c*k/h;
U=zeros(nx+1,nt+1);
U(:,1)=ci(x(:)); U(1,:)=bc_left(t); U(end,:)=bc_right(t);
U(1,1)=(U(1,1)+ci(0))/2; U(end,1)=(U(end,1)+ci(L))/2;
for j=1:nt
    for i=2:nx
        U(i,j+1)=0.5*(U(i+1,j)+U(i-1,j))-0.5*lambda*(U(i+1,j)-U(i-1,j));
    end
end
end
