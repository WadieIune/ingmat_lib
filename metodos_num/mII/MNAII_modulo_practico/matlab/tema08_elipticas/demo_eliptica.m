%DEMO_ELIPTICA Problem with exact u=x*exp(y), Delta u=x*exp(y).
f=@(x,y)x.*exp(y);
bottom=@(x)x; top=@(x)x*exp(1); left=@(y)0*y; right=@(y)2*exp(y);
[U,incre,iter,x,y]=poisson_iterativo(f,bottom,top,left,right,0,2,0,1,20,10,'sor',1.4,1e-8,5000);
fprintf('iter=%d, incre=%g\n',iter,incre);
[X,Y]=meshgrid(x,y); mesh(X,Y,U); title('Poisson SOR');
