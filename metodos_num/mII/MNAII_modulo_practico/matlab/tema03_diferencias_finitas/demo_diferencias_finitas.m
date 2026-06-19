%DEMO_DIFERENCIAS_FINITAS y''=0, y(0)=0, y(1)=1.
[x,y] = diferencias_finitas_lineal_dirichlet(@(x)0*x,@(x)0*x,@(x)0*x,0,1,0,1,10);
disp(max(abs(y-x)))
plot(x,y,'o-',x,x,'--'); grid on; legend('FD','exacta');
