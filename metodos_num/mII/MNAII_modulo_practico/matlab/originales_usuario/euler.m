function y=euler(t0,y0,f,T,n)
  h=(T-t0)/n;
  y=zeros(n+1,1);
  y(1)=y0;
  for i=1:n
    y(i+1)=y(i)+h*f(t0+(i-1)*h,y(i));
  end