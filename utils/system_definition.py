import numpy as np
from scipy.linalg import expm


def discretize_zoh(A_c: np.ndarray, B_c: np.ndarray, dt: float):
    """
    Zero-order-hold discretization using the augmented matrix exponential.
    """
    n = A_c.shape[0]
    m = B_c.shape[1]
    augmented = np.zeros((n + m, n + m))
    augmented[:n, :n] = A_c
    augmented[:n, n:] = B_c
    augmented_exp = expm(augmented * dt)
    A_d = augmented_exp[:n, :n]
    B_d = augmented_exp[:n, n:]
    return A_d, B_d


def get_continuous_double_integrator():
    """
    State x = [position, velocity]^T
    Dynamics: x_dot = A_c x + B_c u
    """
    A_c = np.array([
        [0.0, 1.0],
        [0.0, 0.0],
    ])
    B_c = np.array([
        [0.0],
        [1.0],
    ])
    return A_c, B_c


def get_discrete_double_integrator(dt: float):
    A_c, B_c = get_continuous_double_integrator()
    return discretize_zoh(A_c, B_c, dt)
