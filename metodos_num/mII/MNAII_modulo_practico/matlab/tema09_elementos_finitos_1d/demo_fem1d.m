%DEMO_FEM1D -u''=pi^2 sin(pi*x), u(0)=u(1)=0.
x=linspace(0,1,21);
[~,u]=fem1d_rayleigh_ritz_lineal(@(x)1+0*x,@(x)0*x,@(x)pi^2*sin(pi*x),x);
plot(x,u,'o-',x,sin(pi*x),'--'); grid on; legend('FEM','exacta');
