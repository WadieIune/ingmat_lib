function [x,iter,incre] = Jacobi(A,b,x0,tol,maxiter)
b=b(:);
x0=x0(:);
iter=0;
incre=tol+1;


L=tril(A,-1);
U=triu(A,1);
d=diag(A);

iD=diag(1./d);
N=-(L+U);
while iter<maxiter && incre>tol
    x=iD*N*x0+iD*b;
    
    %incre=norm(x-x0,inf); 
    %incre=norm(b-A*x);
    incre=norm(x-x0,inf)/norm(x0,inf);
    
    iter=iter+1;
    x0=x;
end
if incre>tol
    disp('Necesito más iteraciones')
end

end

