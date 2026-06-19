function [x,iter,incre] = jacobi_sistema(A,b,x0,tol,maxiter)
%JACOBI_SISTEMA Jacobi method for Ax=b.
b=b(:); x=x0(:); D=diag(A); R=A-diag(D); iter=0; incre=tol+1;
while iter<maxiter && incre>tol
    xn=(b-R*x)./D;
    incre=norm(xn-x,inf)/max(1,norm(xn,inf)); x=xn; iter=iter+1;
end
end
