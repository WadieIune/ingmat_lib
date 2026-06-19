function [x,iter,incre] = gauss_seidel_sistema(A,b,x0,tol,maxiter)
%GAUSS_SEIDEL_SISTEMA Gauss-Seidel method for Ax=b.
b=b(:); x=x0(:); n=length(b); iter=0; incre=tol+1;
while iter<maxiter && incre>tol
    xold=x;
    for i=1:n
        s1=A(i,1:i-1)*x(1:i-1);
        s2=A(i,i+1:n)*xold(i+1:n);
        x(i)=(b(i)-s1-s2)/A(i,i);
    end
    incre=norm(x-xold,inf)/max(1,norm(x,inf)); iter=iter+1;
end
end
