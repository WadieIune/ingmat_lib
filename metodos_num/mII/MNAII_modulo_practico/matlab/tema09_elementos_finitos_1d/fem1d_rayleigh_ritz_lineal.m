function [x,u,K,F] = fem1d_rayleigh_ritz_lineal(p,q,f,x)
%FEM1D_RAYLEIGH_RITZ_LINEAL Linear finite elements for -(p u')'+q u=f.
% Homogeneous Dirichlet boundary conditions.
x=x(:); n=length(x); K=zeros(n,n); F=zeros(n,1);
[gx,gw]=gauss_legendre_3();
for e=1:n-1
    xl=x(e); xr=x(e+1); h=xr-xl;
    Ke=zeros(2,2); Fe=zeros(2,1);
    for m=1:length(gw)
        xi=(xl+xr)/2 + h*gx(m)/2; w=gw(m)*h/2;
        phi=[(xr-xi)/h; (xi-xl)/h]; dphi=[-1/h; 1/h];
        Ke=Ke+w*(p(xi)*(dphi*dphi')+q(xi)*(phi*phi'));
        Fe=Fe+w*f(xi)*phi;
    end
    ind=[e e+1]; K(ind,ind)=K(ind,ind)+Ke; F(ind)=F(ind)+Fe;
end
interior=2:n-1; u=zeros(n,1); u(interior)=K(interior,interior)\F(interior);
end

function [x,w]=gauss_legendre_3()
x=[-sqrt(3/5);0;sqrt(3/5)]; w=[5/9;8/9;5/9];
end
