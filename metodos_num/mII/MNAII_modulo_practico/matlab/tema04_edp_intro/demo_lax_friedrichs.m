%DEMO_LAX_FRIEDRICHS Advection test.
[U,x,t] = lax_friedrichs(1,@(x)exp(-50*(x-0.4).^2),@(t)0*t,@(t)0*t,1,80,0.4,80);
mesh(x,t,U'); xlabel('x'); ylabel('t'); zlabel('u'); title('Lax-Friedrichs');
