function [nodes,tri,u,K,F] = fem2d_poisson_dirichlet(f,g,a,b,c,d,nx,ny)
%FEM2D_POISSON_DIRICHLET P1 FEM for -Delta u=f on rectangle, u=g on boundary.
[nodes,tri]=fem2d_malla_rectangular(a,b,c,d,nx,ny);
N=size(nodes,1); K=zeros(N,N); F=zeros(N,1);
for e=1:size(tri,1)
    ind=tri(e,:); [Ke,Fe]=fem2d_local_p1(nodes(ind,:),f);
    K(ind,ind)=K(ind,ind)+Ke; F(ind)=F(ind)+Fe;
end
isbd = abs(nodes(:,1)-a)<1e-12 | abs(nodes(:,1)-b)<1e-12 | abs(nodes(:,2)-c)<1e-12 | abs(nodes(:,2)-d)<1e-12;
u=zeros(N,1); u(isbd)=arrayfun(g,nodes(isbd,1),nodes(isbd,2));
free=find(~isbd); bd=find(isbd);
Ff=F(free)-K(free,bd)*u(bd);
u(free)=K(free,free)\Ff;
end
