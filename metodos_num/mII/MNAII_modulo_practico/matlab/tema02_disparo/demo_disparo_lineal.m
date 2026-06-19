%DEMO_DISPARO_LINEAL Example from the notes.
p = @(x)-2./x; q = @(x)2./x.^2; r = @(x)sin(log(x))./x.^2;
[x,y] = disparo_lineal_dirichlet(p,q,r,1,2,1,2,20);
plot(x,y,'o-'); grid on; xlabel('x'); ylabel('y'); title('Disparo lineal Dirichlet');
