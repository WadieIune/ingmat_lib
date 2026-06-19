function [x,iter,incre] = JSOR(w,A,b,x0,tol,maxiter)
b=b(:);
x0=x0(:);
iter=1;
incre=tol+1;

d=diag(A);
iD=diag(1./d);
while iter<maxiter && incre>tol
    r=b-A*x0;
    x=x0+w*iD*r;
    
    %incre=norm(x-x0,inf)/norm(x,inf); 
    incre=norm(x-x0,inf); 
    iter=iter+1;
    x0=x;
end
if incre>tol
    disp('Necesito más iteraciones')
end
end

