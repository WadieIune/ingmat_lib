function y=euler_vector(t0,y0,f,T,n)
  h=(T-t0)/n;
  p=length(y0);
  y=zeros(n+1,p);
  y(1,:)=y0;
  for i=1:n
    y(i+1,:)=y(i,:)+h*f(t0+(i-1)*h,y(i,:));
  end

  % euler_vector(0,[4,6],@(t,y)[-0.5*y(1),4-0.3*y(2)-0.1*y(1)],2,5)