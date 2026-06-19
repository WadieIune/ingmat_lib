function [x,Y,iter,incre] = diferencias_finitas_no_lineal(f,fy,fz,a,b,alfa,beta,N,tol,maxiter)
%DIFFERENCIAS_FINITAS_NO_LINEAL Newton for y''=f(x,y,y'), Dirichlet.
h=(b-a)/(N+1); x=(a:h:b)';
Y=linspace(alfa,beta,N+2)';
iter=0; incre=tol+1;
while incre>tol && iter<maxiter
    F=zeros(N,1); J=zeros(N,N);
    for i=1:N
        idx=i+1; xi=x(idx);
        z=(Y(idx+1)-Y(idx-1))/(2*h);
        F(i)=Y(idx+1)-2*Y(idx)+Y(idx-1)-h^2*f(xi,Y(idx),z);
        dL=1+h/2*fz(xi,Y(idx),z);
        dC=-2-h^2*fy(xi,Y(idx),z);
        dR=1-h/2*fz(xi,Y(idx),z);
        if i>1, J(i,i-1)=dL; end
        J(i,i)=dC;
        if i<N, J(i,i+1)=dR; end
    end
    delta = -J\F;
    Y(2:end-1)=Y(2:end-1)+delta;
    incre=max(abs(delta)); iter=iter+1;
end
end
