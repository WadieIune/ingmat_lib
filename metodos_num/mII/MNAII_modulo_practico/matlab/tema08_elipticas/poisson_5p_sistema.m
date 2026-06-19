function [U,x,y,A,rhs] = poisson_5p_sistema(f,bottom,top,left,right,a,b,c,d,nx,ny)
%POISSON_5P_SISTEMA Dense five-point system for Delta u=f with Dirichlet BCs.
h=(b-a)/nx; k=(d-c)/ny; x=a:h:b; y=c:k:d;
mx=nx-1; my=ny-1; N=mx*my; A=zeros(N,N); rhs=zeros(N,1);
idx=@(i,j)(i-1)*mx+j; % i in y, j in x
for i=1:my
    for j=1:mx
        row=idx(i,j); xi=x(j+1); yi=y(i+1);
        A(row,row)=2/h^2+2/k^2; rhs(row)=-f(xi,yi);
        if j>1, A(row,idx(i,j-1))=-1/h^2; else, rhs(row)=rhs(row)+left(yi)/h^2; end
        if j<mx, A(row,idx(i,j+1))=-1/h^2; else, rhs(row)=rhs(row)+right(yi)/h^2; end
        if i>1, A(row,idx(i-1,j))=-1/k^2; else, rhs(row)=rhs(row)+bottom(xi)/k^2; end
        if i<my, A(row,idx(i+1,j))=-1/k^2; else, rhs(row)=rhs(row)+top(xi)/k^2; end
    end
end
sol=A\rhs; U=zeros(ny+1,nx+1);
U(1,:)=bottom(x); U(end,:)=top(x); U(:,1)=left(y(:)); U(:,end)=right(y(:));
for i=1:my
    for j=1:mx
        U(i+1,j+1)=sol(idx(i,j));
    end
end
end
