function [x,y,A,d] = diferencias_finitas_lineal_robin(p,q,r,a,b,left,right,M)
%DIFFERENCIAS_FINITAS_LINEAL_ROBIN Dense FD system with Robin/mixed BCs.
% left=[A B C] means A*y(a)+B*y'(a)=C. M is number of subintervals.
h=(b-a)/M; x=(a:h:b)';
N=M+1; A=zeros(N,N); d=zeros(N,1);
A0=left(1); B0=left(2); C0=left(3);
A1=right(1); B1=right(2); C1=right(3);
if M < 2, error('M must be at least 2.'); end
A(1,1)=A0-3*B0/(2*h); A(1,2)=4*B0/(2*h); A(1,3)=-B0/(2*h); d(1)=C0;
for i=2:M
    xi=x(i); px=p(xi); qx=q(xi); rx=r(xi);
    A(i,i-1)=-(1+h*px/2);
    A(i,i)=2+h^2*qx;
    A(i,i+1)=-(1-h*px/2);
    d(i)=-h^2*rx;
end
A(N,N)=A1+3*B1/(2*h); A(N,N-1)=-4*B1/(2*h); A(N,N-2)=B1/(2*h); d(N)=C1;
y=A\d;
end
