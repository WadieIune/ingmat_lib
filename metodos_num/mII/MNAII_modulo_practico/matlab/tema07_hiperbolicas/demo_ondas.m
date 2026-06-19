%DEMO_ONDAS u_tt=4u_xx, exacta sin(pi*x)cos(2*pi*t).
[U,x,t]=ondas_explicito_dirichlet(2,@(x)sin(pi*x),@(x)0*x,@(t)0*t,@(t)0*t,0,1,20,1,40);
exacta=sin(pi*x).*cos(2*pi*t(end));
fprintf('Error max=%g\n',max(abs(U(:,end)-exacta)));
plot(x,U(:,end),'o-',x,exacta,'--'); grid on; legend('num','exacta');
