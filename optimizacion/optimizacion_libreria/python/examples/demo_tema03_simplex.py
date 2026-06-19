import numpy as np
from optimlib import simplex

# max 50 x1 + 40 x2, s.a. 4x1+3x2<=240, 2x1+3x2<=180, x>=0
c = np.array([50, 40])
A = np.array([[4, 3], [2, 3]])
b = np.array([240, 180])
res = simplex(c, A, b, maximize=True)
print(res.x, res.fun)
