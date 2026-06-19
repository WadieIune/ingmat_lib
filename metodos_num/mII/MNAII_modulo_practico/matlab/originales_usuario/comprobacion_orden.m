N=2;
Nmax=10;
difer=zeros(Nmax,1);
resV=rk4(1,2,@(t,y)-y/(t^2*y-t),2,N/2);
res=resV(end);
for i=1:Nmax
    resV2=rk4(1,2,@(t,y)-y/(t^2*y-t),2,N);
    res2=resV2(end);
    difer(i)=res2-res;
    res=res2;
    N=N+N;
end
coci=difer(1:end-1)./difer(2:end) % se va a 2^4.