
import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import minimize_scalar, linprog

def print_a_function(f, values):
    # Displays the graph of f(x) for the given values
    y = [f(x) for x in values]
    plt.plot(values, y, label='f(x)')
    plt.grid()
    plt.legend()
    plt.show()


# 2. Bisection Method
def find_root_bisection(f, a, b, eps=0.001):
    
    # Find the root of f in [a, b] with eps precision
    while (b - a) / 2 > eps:
        m = (a + b) / 2
        if f(m) == 0:
            return m
        elif f(a) * f(m) < 0:
            b = m
        else:
            a = m
    return (a + b) / 2


# 3. Newton-Raphson Method
def find_root_newton_raphson(f, f_prime, start=0, eps=0.001, max_iter=1000):
    # Find the root of f using the Newton-Raphson method
    x = start
    for _ in range(max_iter):
        dx = f(x) / f_prime(x)
        x_new = x - dx
        if abs(dx) < eps:
            return x_new
        x = x_new
    raise ValueError("Did not converge")


# 4. Gradient Descent
def gradient_descent(f, f_prime, start, learning_rate=0.1, eps=0.001, max_iter=10000):
    
    # Find the minimum of f using gradient descent
    x = start
    for _ in range(max_iter):
        dx = learning_rate * f_prime(x)
        x_new = x - dx
        if abs(f_prime(x_new)) < eps:
            return x_new
        x = x_new
    raise ValueError("Did not converge")


# 5. Linear Problem via Simplex
def solve_linear_problem(A, b, c):

    # linprog minimizes by default; we use the vector c as is to match the test
    res = linprog(c, A_ub=A, b_ub=b, method='highs')
    return res.fun, res.x

