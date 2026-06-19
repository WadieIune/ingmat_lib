function [nodes,tri] = fem2d_malla_rectangular(a,b,c,d,nx,ny)
%FEM2D_MALLA_RECTANGULAR Rectangle mesh split into two triangles per cell.
[xg,yg]=meshgrid(linspace(a,b,nx+1),linspace(c,d,ny+1));
nodes=[xg(:),yg(:)];
tri=zeros(2*nx*ny,3); e=0;
idx=@(i,j)(i-1)*(nx+1)+j;
for i=1:ny
    for j=1:nx
        n1=idx(i,j); n2=idx(i,j+1); n3=idx(i+1,j); n4=idx(i+1,j+1);
        e=e+1; tri(e,:)=[n1 n2 n4];
        e=e+1; tri(e,:)=[n1 n4 n3];
    end
end
end
