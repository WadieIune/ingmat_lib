import numpy as np
from mna2.bvp import shooting_linear_dirichlet, shooting_nonlinear_newton

p = lambda x: -2/x
q = lambda x: 2/x**2
r = lambda x: np.sin(np.log(x))/x**2
res = shooting_linear_dirichlet(p, q, r, 1.0, 2.0, 1.0, 2.0, 40)
print('disparo lineal y(2)=', res.y[-1])

f = lambda x, y, z: -z*z - y + np.log(x)
fy = lambda x, y, z: -1.0
fz = lambda x, y, z: -2.0*z
res2 = shooting_nonlinear_newton(f, fy, fz, 1.0, 2.0, 0.0, np.log(2.0), 40, 0.0)
print('disparo no lineal slope=', res2.parameter, 'y(2)=', res2.y[-1])
