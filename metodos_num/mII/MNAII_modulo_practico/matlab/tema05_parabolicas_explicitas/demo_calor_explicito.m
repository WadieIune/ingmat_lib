%DEMO_CALOR_EXPLICITO u_t=u_xx, u=sin(pi*x) at t=0.
[U,x,t,lambda]=calor_explicito_dirichlet(1,@(x)sin(pi*x),@(t)0*t,@(t)0*t,1,20,0.05,200);
fprintf('lambda=%g\n',lambda);
plot(x,U(:,end),'o-',x,exp(-pi^2*t(end))*sin(pi*x),'--'); grid on; legend('num','exacta');
