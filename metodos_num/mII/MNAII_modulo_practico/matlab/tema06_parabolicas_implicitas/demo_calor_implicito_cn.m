%DEMO_CALOR_IMPLICITO_CN Compare implicit Euler and Crank-Nicolson.
[U1,x,t]=calor_implicito_dirichlet(1,@(x)sin(pi*x),@(t)0*t,@(t)0*t,1,10,0.5,50);
[U2,~,~]=calor_crank_nicolson(1,@(x)sin(pi*x),@(t)0*t,@(t)0*t,1,10,0.5,50);
exacta=exp(-pi^2*t(end))*sin(pi*x(:));
fprintf('Error implicito=%g, CN=%g\n',max(abs(U1(:,end)-exacta)),max(abs(U2(:,end)-exacta)));
plot(x,U1(:,end),'o-',x,U2(:,end),'s-',x,exacta,'--'); grid on; legend('impl','CN','exacta');
