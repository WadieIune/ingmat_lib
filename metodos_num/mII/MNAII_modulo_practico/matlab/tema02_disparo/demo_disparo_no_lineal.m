%DEMO_DISPARO_NO_LINEAL y''=-(y')^2-y+log(x), y(1)=0, y(2)=log(2).
f = @(x,y,z)-z.^2-y+log(x);
fy = @(x,y,z)-1+0*x;
fz = @(x,y,z)-2*z;
[x,y,~,s,iter] = disparo_no_lineal_newton(f,fy,fz,1,2,0,log(2),40,0,1e-8,20);
fprintf('s=%g, iter=%d\n',s,iter);
plot(x,y,'o-'); grid on; xlabel('x'); ylabel('y'); title('Disparo no lineal Newton');
