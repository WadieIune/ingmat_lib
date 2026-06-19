import numpy as np
from optimlib import gradient_descent, newton_nd

f = lambda x: (x[0]-2)**2 + (x[1]-3)**2 + np.exp(x[0]**2 + x[1]**2)
g = lambda x: np.array([2*(x[0]-2) + 2*x[0]*np.exp(x[0]**2+x[1]**2),
                        2*(x[1]-3) + 2*x[1]*np.exp(x[0]**2+x[1]**2)])
H = lambda x: np.array([[2+2*np.exp(x[0]**2+x[1]**2)+4*x[0]**2*np.exp(x[0]**2+x[1]**2), 4*x[0]*x[1]*np.exp(x[0]**2+x[1]**2)],
                        [4*x[0]*x[1]*np.exp(x[0]**2+x[1]**2), 2+2*np.exp(x[0]**2+x[1]**2)+4*x[1]**2*np.exp(x[0]**2+x[1]**2)]])
print('Gradiente:', gradient_descent(f, g, [0, 0], step='armijo').x)
print('Newton:', newton_nd(f, g, H, [0, 0]).x)
