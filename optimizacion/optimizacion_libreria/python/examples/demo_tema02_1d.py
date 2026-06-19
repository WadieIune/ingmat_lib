from optimlib import dichotomous_search, golden_section_search, fibonacci_search, newton_1d

f = lambda x: x**4 - 0.25
print('Dicotomica:', dichotomous_search(f, -0.5, 1.0, epsilon=1e-3, tol=1e-5).x)
print('Aurea:', golden_section_search(f, -0.5, 1.0, tol=1e-5).x)
print('Fibonacci:', fibonacci_search(f, -0.5, 1.0, tol=1e-5).x)

df = lambda x: 4*x**3 + 3*x**2 - 4*x - 4
d2f = lambda x: 12*x**2 + 6*x - 4
print('Newton 1D:', newton_1d(df, d2f, x0=0.5).x)
