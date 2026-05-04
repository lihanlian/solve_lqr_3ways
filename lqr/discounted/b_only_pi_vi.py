"""
Discounted LQR with B-only policy/value iteration.

This module assumes only B, Q, R, gamma are known in the update formulas.
State transitions are provided through a black-box transition_fn(x, u) -> x_next.
The drift A is never read directly inside the update equations.
"""

from __future__ import annotations

from typing import Callable

import numpy as np
import torch
import torch.nn as nn

from utils.util import configure_torch_reproducibility, symmetrize_torch


class ValueKernelMatrix(nn.Module):
    """Quadratic critic V(x)=x^T P x, with symmetric P."""

    def __init__(self, state_dim: int):
        super().__init__()
        self.raw_matrix = nn.Parameter(torch.zeros(state_dim, state_dim))

    def value_matrix(self) -> torch.Tensor:
        return symmetrize_torch(self.raw_matrix)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        P = self.value_matrix()
        return torch.einsum("bi,ij,bj->b", x, P, x).unsqueeze(-1)


def sample_transition_batch(
    transition_fn: Callable[[np.ndarray, np.ndarray], np.ndarray],
    K: np.ndarray,
    Q: np.ndarray,
    R: np.ndarray,
    n_state: int,
    num_samples: int,
    state_std: float,
    rng: np.random.Generator,
):
    """Sample (x, u, x_next, stage_cost) under policy u=-Kx."""
    X = rng.normal(0.0, state_std, size=(num_samples, n_state))
    U = -(X @ K.T)
    Xn = np.stack([transition_fn(X[i], U[i]) for i in range(num_samples)])
    stage = np.sum((X @ Q) * X, axis=1, keepdims=True) + np.sum((U @ R) * U, axis=1, keepdims=True)
    return X, U, Xn, stage


def policy_evaluation_td(
    critic: ValueKernelMatrix,
    optimizer: torch.optim.Optimizer,
    X: np.ndarray,
    Xn: np.ndarray,
    stage: np.ndarray,
    gamma: float,
    epochs: int,
    batch_size: int,
    seed: int,
    shuffle_gen: torch.Generator,
    iteration_id: int,
) -> np.ndarray:
    """TD residual-gradient policy evaluation for fixed-policy samples."""
    g = float(gamma)
    x_t = torch.tensor(X, dtype=torch.float32)
    x_next_t = torch.tensor(Xn, dtype=torch.float32)
    stage_t = torch.tensor(stage, dtype=torch.float32)
    N = x_t.shape[0]

    for ep in range(1, epochs + 1):
        shuffle_gen.manual_seed(seed + 1000 * iteration_id + ep)
        perm = torch.randperm(N, generator=shuffle_gen)
        for i in range(0, N, batch_size):
            idx = perm[i : i + batch_size]
            xb = x_t[idx]
            xnb = x_next_t[idx]
            cb = stage_t[idx]

            delta = critic(xb) - (cb + g * critic(xnb))
            loss = torch.mean(delta ** 2)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

    # We only read the learned matrix here; no gradient graph is needed.
    with torch.no_grad():
        P = critic.value_matrix().cpu().numpy()
    return P


def value_update_td(
    critic: ValueKernelMatrix,
    optimizer: torch.optim.Optimizer,
    X: np.ndarray,
    Xn: np.ndarray,
    stage: np.ndarray,
    target_P: np.ndarray,
    gamma: float,
    epochs: int,
    batch_size: int,
    seed: int,
    shuffle_gen: torch.Generator,
    iteration_id: int,
) -> np.ndarray:
    """Value-iteration style update V_{j+1}(x) ~ r + gamma V_j(x_next)."""
    g = float(gamma)
    x_t = torch.tensor(X, dtype=torch.float32)
    x_next_t = torch.tensor(Xn, dtype=torch.float32)
    stage_t = torch.tensor(stage, dtype=torch.float32)
    target_P_t = torch.tensor(target_P, dtype=torch.float32)
    N = x_t.shape[0]

    # Target bootstrap term is fixed during this update, so disable autograd.
    with torch.no_grad():
        v_next_prev = torch.einsum("bi,ij,bj->b", x_next_t, target_P_t, x_next_t).unsqueeze(-1)

    for ep in range(1, epochs + 1):
        shuffle_gen.manual_seed(seed + 2000 * iteration_id + ep)
        perm = torch.randperm(N, generator=shuffle_gen)
        for i in range(0, N, batch_size):
            idx = perm[i : i + batch_size]
            xb = x_t[idx]
            cb = stage_t[idx]
            target = cb + g * v_next_prev[idx]

            pred = critic(xb)
            loss = torch.mean((pred - target) ** 2)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

    # We only export the learned value matrix; gradients are not required.
    with torch.no_grad():
        P = critic.value_matrix().cpu().numpy()
    return P


def policy_improvement_b_only(
    critic: ValueKernelMatrix,
    B: np.ndarray,
    R: np.ndarray,
    gamma: float,
    Xn: np.ndarray,
) -> np.ndarray:
    """
    Policy improvement following the analytic law (e.g. eq. 62 in the text):

        u = -(γ/2) R^{-1} B^T ∇_x V(x_{k+1})

    with ∇V taken at successor states x_{k+1} from the transition batch ``Xn``.

    Why we still return a matrix ``K`` for ``u = -K x`` in rollouts:

    For this critic, V(x) = x^T P x (symmetric P), so ∇V(z) = 2 P z at **every**
    z. Substituting into the law at z = x_{k+1} gives
    u = -γ R^{-1} B^T P x_{k+1}. The same P defines the **stationary** linear greedy
    policy u(x) = -γ R^{-1} B^T P x, i.e. K = γ R^{-1} B^T P. So we do **not**
    need a second autograd on I_n: ``K`` is computed from ``P`` alone.

    We still run ``forward`` + ``autograd`` on ``Xn`` so the implementation
    explicitly evaluates ∇V at x_{k+1} on data; we then check numerically that
    those gradients imply the same batch actions as ``-x_{k+1} K^T``.
    """
    device = next(critic.parameters()).device
    dtype = next(critic.parameters()).dtype

    # ∇_x V at x = x_{k+1} (paper’s evaluation point) on sampled next states.
    x_next = torch.as_tensor(np.asarray(Xn), dtype=dtype, device=device)
    x_next.requires_grad_(True)
    v_next = critic(x_next)
    (grad_wrt_x_next,) = torch.autograd.grad(v_next.sum(), x_next, create_graph=False)

    g = float(gamma)
    R_inv_t = torch.tensor(np.linalg.inv(R), dtype=dtype, device=device)
    B_t = torch.tensor(B, dtype=dtype, device=device)

    # Paper batch action: U_i = -(γ/2) R^{-1} B^T ∇V(x_{k+1}^i)  (row ∇ as in PyTorch).
    u_from_grad = -(g / 2.0) * (grad_wrt_x_next @ B_t @ R_inv_t)

    # Linear rollout gain from P (unique for this quadratic parameterization).
    with torch.no_grad():
        P_t = critic.value_matrix()
        K_t = g * (R_inv_t @ B_t.T @ P_t)
        u_from_K = -(x_next.detach() @ K_t.T)

    if not torch.allclose(u_from_grad, u_from_K, rtol=5e-3, atol=5e-5):
        raise RuntimeError(
            "Policy improvement consistency check failed: batch actions from "
            "∇V(x_{k+1}) do not match -x_{k+1} K^T for K = γ R^{-1} B^T P. "
            "Is the critic quadratic / P symmetric?"
        )

    return K_t.cpu().numpy()


def discounted_policy_iteration_b_only(
    B: np.ndarray,
    Q: np.ndarray,
    R: np.ndarray,
    gamma: float,
    transition_fn: Callable[[np.ndarray, np.ndarray], np.ndarray],
    K0: np.ndarray,
    n_state: int,
    num_samples: int = 2000,
    state_std: float = 2.0,
    max_outer_iters: int = 40,
    tol_K: float = 1e-8,
    seed: int = 0,
    eval_epochs: int = 300,
    eval_lr: float = 1e-2,
    eval_batch_size: int = 256,
) -> dict:
    """B-only policy iteration with TD policy-evaluation and greedy improvement."""
    g = float(gamma)
    rng = np.random.default_rng(seed)
    K = np.asarray(K0, dtype=np.float64).copy()
    shuffle_gen = configure_torch_reproducibility(seed)
    critic = ValueKernelMatrix(state_dim=n_state)
    optimizer = torch.optim.Adam(critic.parameters(), lr=eval_lr)
    last_delta_K = float("inf")
    converged = False
    it = 0

    for it in range(1, max_outer_iters + 1):
        X, _, Xn, stage = sample_transition_batch(
            transition_fn=transition_fn,
            K=K,
            Q=Q,
            R=R,
            n_state=n_state,
            num_samples=num_samples,
            state_std=state_std,
            rng=rng,
        )

        P = policy_evaluation_td(
            critic=critic,
            optimizer=optimizer,
            X=X,
            Xn=Xn,
            stage=stage,
            gamma=g,
            epochs=eval_epochs,
            batch_size=eval_batch_size,
            seed=seed,
            shuffle_gen=shuffle_gen,
            iteration_id=it,
        )

        K_new = policy_improvement_b_only(
            critic=critic,
            B=B,
            R=R,
            gamma=g,
            Xn=Xn,
        )

        last_delta_K = float(np.linalg.norm(K_new - K, ord="fro"))
        K = K_new
        if last_delta_K < tol_K:
            converged = True
            break

    return {
        "P": P,
        "K": K,
        "iterations": it,
        "converged": converged,
        "last_delta_K": last_delta_K,
    }


def discounted_value_iteration_b_only(
    B: np.ndarray,
    Q: np.ndarray,
    R: np.ndarray,
    gamma: float,
    transition_fn: Callable[[np.ndarray, np.ndarray], np.ndarray],
    K0: np.ndarray,
    n_state: int,
    num_samples: int = 2000,
    state_std: float = 2.0,
    max_outer_iters: int = 40,
    tol_K: float = 1e-8,
    seed: int = 0,
    eval_epochs: int = 300,
    eval_lr: float = 1e-2,
    eval_batch_size: int = 256,
) -> dict:
    """
    B-only value iteration.

    Per iteration j:
    - collect samples using current policy K_j
    - value update: fit V_{j+1}(x) ~ r(x, u_j) + gamma V_j(x_next)
    - policy improvement from P_{j+1}
    """
    g = float(gamma)
    rng = np.random.default_rng(seed)
    K = np.asarray(K0, dtype=np.float64).copy()
    P_prev = np.zeros((n_state, n_state), dtype=np.float64)
    shuffle_gen = configure_torch_reproducibility(seed + 123)
    critic = ValueKernelMatrix(state_dim=n_state)
    optimizer = torch.optim.Adam(critic.parameters(), lr=eval_lr)
    last_delta_K = float("inf")
    last_delta_P = float("inf")
    converged = False
    it = 0

    for it in range(1, max_outer_iters + 1):
        X, _, Xn, stage = sample_transition_batch(
            transition_fn=transition_fn,
            K=K,
            Q=Q,
            R=R,
            n_state=n_state,
            num_samples=num_samples,
            state_std=state_std,
            rng=rng,
        )

        P_new = value_update_td(
            critic=critic,
            optimizer=optimizer,
            X=X,
            Xn=Xn,
            stage=stage,
            target_P=P_prev,
            gamma=g,
            epochs=eval_epochs,
            batch_size=eval_batch_size,
            seed=seed + 13,
            shuffle_gen=shuffle_gen,
            iteration_id=it,
        )

        K_new = policy_improvement_b_only(
            critic=critic,
            B=B,
            R=R,
            gamma=g,
            Xn=Xn,
        )

        last_delta_K = float(np.linalg.norm(K_new - K, ord="fro"))
        last_delta_P = float(np.linalg.norm(P_new - P_prev, ord="fro"))
        K = K_new
        P_prev = P_new
        if max(last_delta_K, last_delta_P) < tol_K:
            converged = True
            break

    return {
        "P": P_prev,
        "K": K,
        "iterations": it,
        "converged": converged,
        "last_delta_P": last_delta_P,
        "last_delta_K": last_delta_K,
    }
