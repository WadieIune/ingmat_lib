function [x,iter,incre] = sor_sistema(A,b,x0,omega,tol,maxiter)
%SOR_SISTEMA Successive over-relaxation for Ax=b.
b=b(:); x=x0(:); n=length(b); iter=0; incre=tol+1;
while iter<maxiter && incre>tol
    xold=x;
    for i=1:n
        sigma=A(i,1:i-1)*x(1:i-1)+A(i,i+1:n)*xold(i+1:n);
        x(i)=(1-omega)*xold(i)+omega*(b(i)-sigma)/A(i,i);
    end
    incre=norm(x-xold,inf)/max(1,norm(x,inf)); iter=iter+1;
end
end
