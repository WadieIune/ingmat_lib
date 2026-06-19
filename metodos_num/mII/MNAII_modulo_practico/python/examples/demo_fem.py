import numpy as np
from mna2.fem import fem1d_rayleigh_ritz_linear, fem2d_poisson_dirichlet

x = np.linspace(0, 1, 21)
_, u, _, _ = fem1d_rayleigh_ritz_linear(lambda x: 1.0, lambda x: 0.0, lambda x: np.pi**2*np.sin(np.pi*x), x)
print('FEM1D error=', np.max(np.abs(u - np.sin(np.pi*x))))

f = lambda x, y: 2*np.pi**2*np.sin(np.pi*x)*np.sin(np.pi*y)
g = lambda x, y: 0.0
nodes, tri, uh, _, _ = fem2d_poisson_dirichlet(f, g, 0, 1, 0, 1, 8, 8)
exact = np.sin(np.pi*nodes[:,0])*np.sin(np.pi*nodes[:,1])
print('FEM2D nodal error=', np.max(np.abs(uh-exact)))
