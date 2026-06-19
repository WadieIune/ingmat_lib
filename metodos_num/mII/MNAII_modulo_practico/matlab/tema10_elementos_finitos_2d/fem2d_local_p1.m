function [Ke,Fe,area] = fem2d_local_p1(coords,f)
%FEM2D_LOCAL_P1 Local stiffness/load for -Delta u=f with P1 triangles.
x=coords(:,1); y=coords(:,2);
area=abs(det([1 x(1) y(1);1 x(2) y(2);1 x(3) y(3)]))/2;
beta=[y(2)-y(3); y(3)-y(1); y(1)-y(2)];
gamma=[x(3)-x(2); x(1)-x(3); x(2)-x(1)];
Ke=(beta*beta'+gamma*gamma')/(4*area);
xc=mean(x); yc=mean(y); Fe=f(xc,yc)*area/3*ones(3,1);
end
