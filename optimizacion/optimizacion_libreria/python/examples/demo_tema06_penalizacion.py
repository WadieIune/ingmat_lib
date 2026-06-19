from optimlib import penalty_method

f = lambda x: x[0]**2 + x[1]**2
h = lambda x: x[0] + x[1] - 1
res = penalty_method(f, [40, 40], eq_constraints=[h], rho0=1, beta=100)
print(res.x, res.fun, res.extra)
