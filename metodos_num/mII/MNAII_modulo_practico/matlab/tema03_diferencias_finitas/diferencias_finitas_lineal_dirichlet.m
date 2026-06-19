function [x,y,A,d] = diferencias_finitas_lineal_dirichlet(p,q,r,a,b,alfa,beta,N)
%DIFFERENCIAS_FINITAS_LINEAL_DIRICHLET y''=p y' + q y + r, Dirichlet.
h=(b-a)/(N+1);
x=(a:h:b)';
X=x(2:end-1);
px=p(X); qx=q(X); rx=r(X);
dp=2+h^2*qx(:);
ds=-1+h/2*px(1:end-1); 
di=-1-h/2*px(2:end);
d=-h^2*rx(:);
d(1)=d(1)+(1+h/2*px(1))*alfa;
d(end)=d(end)+(1-h/2*px(end))*beta;
interior=crout_tridiagonal(dp,ds(:),di(:),d);
y=[alfa;interior;beta];
A=diag(dp)+diag(ds(:),1)+diag(di(:),-1);
end
