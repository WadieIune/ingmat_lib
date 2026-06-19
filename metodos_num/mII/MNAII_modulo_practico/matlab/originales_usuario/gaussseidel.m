function x=gaussseidel(A,b,x,k)
  M=tril(A);
  N=M-A;
  for i=1:k
    x=substriinf(M,b+N*x);
  end
end