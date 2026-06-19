N=2;
Nmax=10;
difer=zeros(Nmax,1);
resV=DisparoLineal(@(x,u)[u(2);-2/x*u(2)+2/x^2*u(1)+sin(log(x))/x^2], ...
 @(x,v)[v(2);-2/x*v(2)+2/x^2*v(1)],1,2,N/2,1,2);
res=resV(N/2);
for i=1:Nmax
    resV2=DisparoLineal(@(x,u)[u(2);-2/x*u(2)+2/x^2*u(1)+sin(log(x))/x^2], ...
 @(x,v)[v(2);-2/x*v(2)+2/x^2*v(1)],1,2,N,1,2);
    res2=resV2(N/2);
    difer(i)=res2-res;
    res=res2;
    N=N+N;
end
coci=difer(1:end-1)./difer(2:end) % se va a 2^1 con Euler.

function y=DisparoLineal(PVI1,PVI2,a,b,n,alfa,beta)
Y1=euler_vector(a,[alfa,0]',PVI1,b,n);
Y2=euler_vector(a,[0,1]',PVI2,b,n);
y=Y1(:,1)+((beta-Y1(end,1))/Y2(end,1))*Y2(:,1);
end

function y=euler_vector(t0,y0,f,T,n)
  h=(T-t0)/n;
  p=length(y0);
  y=zeros(n+1,p);
  y(1,:)=y0;
  for i=1:n
    y(i+1,:)=y(i,:)+h*f(t0+(i-1)*h,y(i,:))';
  end
end