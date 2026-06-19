%DEMO_FEM2D -Delta u=2*pi^2 sin(pi*x)sin(pi*y), u=0.
f=@(x,y)2*pi^2*sin(pi*x).*sin(pi*y); g=@(x,y)0*x;
[nodes,tri,u]=fem2d_poisson_dirichlet(f,g,0,1,0,1,12,12);
trisurf(tri,nodes(:,1),nodes(:,2),u); shading interp; title('FEM 2D P1');
