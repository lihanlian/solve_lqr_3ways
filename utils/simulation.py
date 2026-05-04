import numpy as np


def rollout_closed_loop(
    A: np.ndarray,
    B: np.ndarray,
    K: np.ndarray,
    x0: np.ndarray,
    dt: float,
    t_final: float,
):
    n_steps = int(round(t_final / dt))
    n = A.shape[0]
    m = B.shape[1]

    t = np.linspace(0.0, t_final, n_steps + 1)
    x = np.zeros((n_steps + 1, n))
    u = np.zeros((n_steps, m))
    x[0] = x0

    for k in range(n_steps):
        u[k] = -(K @ x[k]).reshape(-1)
        x[k + 1] = A @ x[k] + B @ u[k]

    return {"t": t, "x": x, "u": u}


def total_quadratic_cost(x: np.ndarray, u: np.ndarray, Q: np.ndarray, R: np.ndarray):
    cost = 0.0
    for k in range(u.shape[0]):
        xk = x[k]
        uk = u[k]
        cost += float(xk.T @ Q @ xk + uk.T @ R @ uk)
    return cost
