%Ejemplo 3: 

A=[4 3 0; 3 4 -1; 0 -1 4];
%cond(A) 
b=[24,30,-24];
x0=[1,1,1];
tol=10^(-7);
maxiter=40;

[x,iter,incre] = Gauss_Seidel(A,b,x0,tol,maxiter)

%%
w=1.25;
[xS,iterS,increS] = SOR(w,A,b,x0,tol,maxiter)