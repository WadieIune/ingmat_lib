import numpy as np
from mna2.pde import heat_explicit_dirichlet, heat_implicit_dirichlet, heat_crank_nicolson_dirichlet

ci = lambda x: np.sin(np.pi*x)
zero = lambda t: np.zeros_like(t, dtype=float)
Ue, x, t, lam = heat_explicit_dirichlet(1.0, ci, zero, zero, 1.0, 20, 0.05, 200)
Ui, _, _, _ = heat_implicit_dirichlet(1.0, ci, zero, zero, 1.0, 20, 0.5, 50)
Uc, _, tc, _ = heat_crank_nicolson_dirichlet(1.0, ci, zero, zero, 1.0, 20, 0.5, 50)
print('lambda explicit=', lam)
print('max CN at final time=', np.max(np.abs(Uc[:, -1])))
