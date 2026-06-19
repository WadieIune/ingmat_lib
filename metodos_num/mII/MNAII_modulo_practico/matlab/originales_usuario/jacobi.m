function x=jacobi(A,b,x,k)
  M=triu(tril(A));
  N=M-A;
  for i=1:k
    x=(b+N*x)./diag(M);
  end
end