import numpy as np
from scipy.linalg import solve_discrete_are, solve_discrete_lyapunov

from utils.util import symmetrize_np as symmetrize


def policy_improvement(A: np.ndarray, B: np.ndarray, R: np.ndarray, P: np.ndarray) -> np.ndarray:
    """
    Greedy / policy-improvement step for discrete-time LQR.

    For a quadratic value matrix P, return the improved linear feedback gain K
    for u_k = -K x_k.
    """
    G = R + B.T @ P @ B
    F = B.T @ P @ A
    K = np.linalg.solve(G, F)
    return K


compute_gain_from_P = policy_improvement


def solve_ground_truth_lqr(A: np.ndarray, B: np.ndarray, Q: np.ndarray, R: np.ndarray):
    P = solve_discrete_are(A, B, Q, R)
    P = symmetrize(P)
    K = policy_improvement(A, B, R, P)
    eig_closed_loop = np.linalg.eigvals(A - B @ K)
    return {"P": P, "K": K, "eig_closed_loop": eig_closed_loop}


def policy_evaluation(A: np.ndarray, B: np.ndarray, Q: np.ndarray, R: np.ndarray, K: np.ndarray):
    """
    Exact policy evaluation for a fixed linear policy u = -Kx.

    Solves:
        P = (A - BK)^T P (A - BK) + (Q + K^T R K)
    """
    A_cl = A - B @ K
    Q_cl = Q + K.T @ R @ K
    P = solve_discrete_lyapunov(A_cl.T, Q_cl)
    return symmetrize(P)


def policy_iteration(
    A: np.ndarray,
    B: np.ndarray,
    Q: np.ndarray,
    R: np.ndarray,
    K0: np.ndarray,
    max_iters: int = 200,
    tol: float = 1e-10,
):
    K = K0.copy()
    last_delta_P = np.inf
    last_delta_K = np.inf
    converged = False

    for it in range(1, max_iters + 1):
        P = policy_evaluation(A, B, Q, R, K)
        K_new = policy_improvement(A, B, R, P)

        P_new = policy_evaluation(A, B, Q, R, K_new)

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
    max_iters: int = 200,
    tol: float = 1e-10,
):
    P = symmetrize(P0.copy())
    last_delta_P = np.inf
    last_delta_K = np.inf
    converged = False
    K_prev = np.zeros((B.shape[1], A.shape[0]))

    for it in range(1, max_iters + 1):
        G = R + B.T @ P @ B
        H = B.T @ P @ A

        P_new = Q + A.T @ P @ A - A.T @ P @ B @ np.linalg.solve(G, H)
        P_new = symmetrize(P_new)

        K_new = policy_improvement(A, B, R, P_new)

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
