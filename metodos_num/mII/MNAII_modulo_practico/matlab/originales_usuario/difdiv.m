function [A,v]=difdiv(x,f)
% punto x numérico, función anónima f.
% matriz de diferencias divididas A, diagonal v para Newton.
m=length(x);
A=zeros(m);
for i=1:m
    A(i,1)=f(i);
end

for j=2:m
    for i=j:m
        A(i,j)=(A(i,j-1)-A(i-1,j-1))/(x(i)-x(i-j+1));
    end
end
v=diag(A);
end

