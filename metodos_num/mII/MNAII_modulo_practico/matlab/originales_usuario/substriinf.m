function b=substriinf(A,b)
  n=length(b); 
  for i=1:n 
    for j=1:i-1 
      b(i)=b(i)-A(i,j)*b(j); 
    end 
    b(i)=b(i)/A(i,i); 
  end
end