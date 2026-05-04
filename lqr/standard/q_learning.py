from typing import Optional

import numpy as np
import torch
import torch.nn as nn

from utils.util import configure_torch_reproducibility, symmetrize_torch


class QKernelMatrix(nn.Module):
    """
    Q(x, u) = z^T S z, z = [x; u], with S forced symmetric.

    This class supports:
      - approximate policy evaluation in Q-form
      - greedy policy improvement through the learned quadratic kernel blocks
    """
    def __init__(self, state_dim: int, action_dim: int):
        super().__init__()
        dim = state_dim + action_dim
        self.raw_matrix = nn.Parameter(torch.zeros(dim, dim))
        self.state_dim = state_dim
        self.action_dim = action_dim

    def q_matrix(self) -> torch.Tensor:
        return symmetrize_torch(self.raw_matrix)

    def forward(self, x: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
        z = torch.cat([x, u], dim=1)
        S = self.q_matrix()
        return torch.einsum("bi,ij,bj->b", z, S, z).unsqueeze(-1)

    def greedy_policy_improvement(self, reg: float = 1e-4) -> np.ndarray:
        """
        Greedy policy improvement from the learned Q kernel S.

        Write z = [x; u] and Q(x, u) = z^T S z with symmetric S. Partition

            S = [[S_xx, S_xu], [S_ux, S_uu]],   S_xu = S_ux^T.

        For fixed x, expand only the u-dependent terms:

            Q(x, u) = u^T S_uu u + 2 x^T S_xu u + (terms independent of u)

        because z^T S z = x^T S_xx x + 2 x^T S_xu u + u^T S_uu u.

        First-order condition for minimizing Q in u (convex when S_uu ≻ 0):

            ∇_u Q = 2 S_uu u + 2 S_ux x = 0  =>  u*(x) = -S_uu^{-1} S_ux x.

        The linear feedback u = -K x is therefore K = S_uu^{-1} S_ux.

        `np.linalg.solve(Suu + reg * I, Sux)` implements (S_uu + reg I)^{-1} S_ux;
        reg > 0 keeps the solve stable while S is still being learned.
        """
        with torch.no_grad():
            S = self.q_matrix().cpu().numpy()
        n = self.state_dim
        Sux = S[n:, :n]
        Suu = S[n:, n:]
        K = np.linalg.solve(Suu + reg * np.eye(Suu.shape[0]), Sux)
        return K


def sample_q_learning_data(
    A: np.ndarray,
    B: np.ndarray,
    Q: np.ndarray,
    R: np.ndarray,
    K_policy: np.ndarray,
    num_samples: int,
    state_std: float,
    action_std: float,
    seed: int = 0,
):
    """
    Sample one-step transitions under the current feedback policy with exploration:

        u_k = -K_policy x_k + epsilon_k,   epsilon_k ~ N(0, action_std^2 I).

    This follows the policy-iteration style data collection in adaptive Q-learning:
    state samples are drawn, then actions are generated from the current controller
    (plus probing noise for excitation).
    """
    rng = np.random.default_rng(seed)
    n = A.shape[0]
    m = B.shape[1]
    x = rng.normal(0.0, state_std, size=(num_samples, n))
    exploration = rng.normal(0.0, action_std, size=(num_samples, m))
    u = -(x @ K_policy.T) + exploration
    x_next = x @ A.T + u @ B.T
    stage_cost = np.sum((x @ Q) * x, axis=1, keepdims=True) + np.sum((u @ R) * u, axis=1, keepdims=True)
    return x, u, x_next, stage_cost


def train_model_free_state_action_critic(
    A: np.ndarray,
    B: np.ndarray,
    Q: np.ndarray,
    R: np.ndarray,
    max_epochs: int = 1200,
    tol: float = 1e-8,
    lr: float = 1e-2,
    batch_size: int = 256,
    num_samples: int = 4000,
    state_std: float = 2.0,
    action_std: float = 0.1,
    seed: int = 0,
):
    """
    Model-free fitted Q learning with a quadratic Q critic.

    Here there is an implicit alternation:
      1) critic fitting / approximate Q evaluation
      2) greedy policy improvement from the current critic

    The critic parameters are updated by gradient descent on the fitted Q target.

    Training stops when the Q kernel S and greedy gain K change little between
    successive full passes over the dataset (same idea as fixed-point checks in
    matrix policy/value iteration in `lqr.standard.pi_vi`), or after max_epochs.
    """
    shuffle_gen = configure_torch_reproducibility(seed)
    critic = QKernelMatrix(state_dim=A.shape[0], action_dim=B.shape[1])
    optimizer = torch.optim.Adam(critic.parameters(), lr=lr)

    history = []

    S_prev: Optional[np.ndarray] = None
    K_prev: Optional[np.ndarray] = None
    last_delta_S = float("inf")
    last_delta_K = float("inf")
    converged = False

    for ep in range(1, max_epochs + 1):
        # Collect fresh one-step data under the current greedy policy.
        K_data = critic.greedy_policy_improvement()
        x, u, x_next, stage_cost = sample_q_learning_data(
            A, B, Q, R, K_data, num_samples, state_std, action_std, seed=seed + ep
        )
        x_t = torch.tensor(x, dtype=torch.float32)
        u_t = torch.tensor(u, dtype=torch.float32)
        x_next_t = torch.tensor(x_next, dtype=torch.float32)
        stage_cost_t = torch.tensor(stage_cost, dtype=torch.float32)
        N = x_t.shape[0]

        shuffle_gen.manual_seed(seed + ep)
        perm = torch.randperm(N, generator=shuffle_gen)
        epoch_loss = 0.0
        for i in range(0, N, batch_size):
            idx = perm[i : i + batch_size]
            xb = x_t[idx]
            ub = u_t[idx]
            xnb = x_next_t[idx]
            cb = stage_cost_t[idx]

            with torch.no_grad():
                S = critic.q_matrix()
                n = critic.state_dim
                Sux = S[n:, :n]
                Suu = S[n:, n:]
                reg = 1e-4 * torch.eye(Suu.shape[0], dtype=Suu.dtype, device=Suu.device)
                K = torch.linalg.solve(Suu + reg, Sux)
                u_next = -(xnb @ K.T)
                target = cb + critic(xnb, u_next)

            pred = critic(xb, ub)
            loss = torch.mean((pred - target) ** 2)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            epoch_loss += float(loss.item())
        history.append(epoch_loss)

        with torch.no_grad():
            S_now = critic.q_matrix().cpu().numpy()
        K_now = critic.greedy_policy_improvement()

        if S_prev is not None and K_prev is not None:
            last_delta_S = float(np.linalg.norm(S_now - S_prev, ord="fro"))
            last_delta_K = float(np.linalg.norm(K_now - K_prev, ord="fro"))
            if max(last_delta_S, last_delta_K) < tol:
                converged = True
                break

        S_prev = S_now.copy()
        K_prev = K_now.copy()

    with torch.no_grad():
        S = critic.q_matrix().cpu().numpy()
        K = critic.greedy_policy_improvement()

    return {
        "S": S,
        "K": K,
        "history": history,
        "epochs": ep,
        "converged": converged,
        "last_delta_S": last_delta_S,
        "last_delta_K": last_delta_K,
    }
