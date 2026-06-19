function [U,incre,iter,x,y] = poisson_iterativo(f,bottom,top,left,right,a,b,c,d,nx,ny,metodo,omega,tol,maxiter)
%POISSON_ITERATIVO Solve Delta u=f on rectangle with Dirichlet boundaries.
h=(b-a)/nx; k=(d-c)/ny; x=a:h:b; y=c:k:d;
U=zeros(ny+1,nx+1);
U(1,:)=bottom(x); U(end,:)=top(x); U(:,1)=left(y(:)); U(:,end)=right(y(:));
Uold=U; iter=0; incre=tol+1; lam=h/k; p=1/(2*(1+lam^2)); q=lam^2*p; r=-h^2*p;
while iter<maxiter && incre>tol
    if strcmpi(metodo,'jacobi')
        V=U;
        for i=2:ny
            for j=2:nx
                V(i,j)=q*(U(i+1,j)+U(i-1,j))+p*(U(i,j+1)+U(i,j-1))+r*f(x(j),y(i));
            end
        end
        U=V;
    else
        for i=2:ny
            for j=2:nx
                val=q*(U(i+1,j)+U(i-1,j))+p*(U(i,j+1)+U(i,j-1))+r*f(x(j),y(i));
                if strcmpi(metodo,'sor')
                    U(i,j)=(1-omega)*U(i,j)+omega*val;
                else
                    U(i,j)=val;
                end
            end
        end
    end
    incre=max(max(abs(U-Uold))); Uold=U; iter=iter+1;
end
end
