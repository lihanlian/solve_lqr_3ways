"""
Discrete-time infinite-horizon LQR with discount factor gamma in (0, 1].

Cost: sum_{k=0}^infty gamma^k ( x_k^T Q x_k + u_k^T R u_k )
Dynamics: x_{k+1} = A x_k + B u_k

Equivalently, standard LQR on (sqrt(gamma) A, sqrt(gamma) B) with the same Q, R.
"""

import numpy as np
from scipy.linalg import solve_discrete_are, solve_discrete_lyapunov

from utils.util import symmetrize_np as symmetrize


def policy_improvement(
    A: np.ndarray,
    B: np.ndarray,
    R: np.ndarray,
    P: np.ndarray,
    gamma: float,
) -> np.ndarray:
    """
    Greedy improvement for discounted LQR:

        u*(x) = -(R + gamma B^T P B)^{-1} (gamma B^T P A) x
    """
    g = float(gamma)
    G = R + g * B.T @ P @ B
    F = g * B.T @ P @ A
    K = np.linalg.solve(G, F)
    return K


def solve_ground_truth_lqr(
    A: np.ndarray,
    B: np.ndarray,
    Q: np.ndarray,
    R: np.ndarray,
    gamma: float,
):
    """
    Optimal P from the discounted discrete-time algebraic Riccati equation,
    via scaling: P = ARE(sqrt(gamma) A, sqrt(gamma) B, Q, R).
    """
    g = float(gamma)
    sg = np.sqrt(g)
    A_s = sg * A
    B_s = sg * B
    P = solve_discrete_are(A_s, B_s, Q, R)
    P = symmetrize(P)
    K = policy_improvement(A, B, R, P, gamma)
    eig_closed_loop = np.linalg.eigvals(A - B @ K)
    return {"P": P, "K": K, "eig_closed_loop": eig_closed_loop}


def policy_evaluation(
    A: np.ndarray,
    B: np.ndarray,
    Q: np.ndarray,
    R: np.ndarray,
    K: np.ndarray,
    gamma: float,
):
    """
    Policy evaluation for u = -K x:

        P = Q + K^T R K + gamma (A - BK)^T P (A - BK).

    Stein form: P - (sqrt(gamma) (A-BK)^T) P (sqrt(gamma) (A-BK)) = Q + K^T R K.
    """
    g = float(gamma)
    A_cl = A - B @ K
    Q_cl = Q + K.T @ R @ K
    M = np.sqrt(g) * A_cl.T
    P = solve_discrete_lyapunov(M, Q_cl)
    return symmetrize(P)


def policy_iteration(
    A: np.ndarray,
    B: np.ndarray,
    Q: np.ndarray,
    R: np.ndarray,
    K0: np.ndarray,
    gamma: float,
    max_iters: int = 200,
    tol: float = 1e-10,
):
    K = K0.copy()
    last_delta_P = np.inf
    last_delta_K = np.inf
    converged = False

    for it in range(1, max_iters + 1):
        P = policy_evaluation(A, B, Q, R, K, gamma)
        K_new = policy_improvement(A, B, R, P, gamma)

        P_new = policy_evaluation(A, B, Q, R, K_new, gamma)

        last_delta_P = np.linalg.norm(P_new - P, ord="fro")
        last_delta_K = np.linalg.norm(K_new - K, ord="fro")

        K = K_new
        P = P_new

        if max(last_delta_P, last_delta_K) < tol:
            converged = True
            break

    eig_closed_loop = np.linalg.eigvals(A - B @ K)
    return {
        "P": P,
        "K": K,
        "iterations": it,
        "converged": converged,
        "last_delta_P": last_delta_P,
        "last_delta_K": last_delta_K,
        "eig_closed_loop": eig_closed_loop,
    }


def value_iteration(
    A: np.ndarray,
    B: np.ndarray,
    Q: np.ndarray,
    R: np.ndarray,
    P0: np.ndarray,
    gamma: float,
    max_iters: int = 200,
    tol: float = 1e-10,
):
    """
    Riccati / value-iteration map for discounted LQR:

        P_+ = Q + gamma A^T P A
              - gamma^2 A^T P B (R + gamma B^T P B)^{-1} B^T P A
    """
    g = float(gamma)
    P = symmetrize(P0.copy())
    last_delta_P = np.inf
    last_delta_K = np.inf
    converged = False
    K_prev = np.zeros((B.shape[1], A.shape[0]))

    for it in range(1, max_iters + 1):
        G = R + g * B.T @ P @ B
        H = B.T @ P @ A
        P_new = Q + g * A.T @ P @ A - (g**2) * A.T @ P @ B @ np.linalg.solve(G, H)
        P_new = symmetrize(P_new)

        K_new = policy_improvement(A, B, R, P_new, gamma)

        last_delta_P = np.linalg.norm(P_new - P, ord="fro")
        last_delta_K = np.linalg.norm(K_new - K_prev, ord="fro")

        P = P_new
        K_prev = K_new

        if max(last_delta_P, last_delta_K) < tol:
            converged = True
            break

    eig_closed_loop = np.linalg.eigvals(A - B @ K_prev)
    return {
        "P": P,
        "K": K_prev,
        "iterations": it,
        "converged": converged,
        "last_delta_P": last_delta_P,
        "last_delta_K": last_delta_K,
        "eig_closed_loop": eig_closed_loop,
    }
