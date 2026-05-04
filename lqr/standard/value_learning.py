import numpy as np
import torch
import torch.nn as nn

from utils.util import configure_torch_reproducibility, symmetrize_torch


class ValueKernelMatrix(nn.Module):
    """
    V(x) = x^T P x, with P forced symmetric by construction.

    This class is for policy evaluation, not policy improvement.
    """
    def __init__(self, state_dim: int):
        super().__init__()
        self.raw_matrix = nn.Parameter(torch.zeros(state_dim, state_dim))

    def value_matrix(self) -> torch.Tensor:
        return symmetrize_torch(self.raw_matrix)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        P = self.value_matrix()
        return torch.einsum("bi,ij,bj->b", x, P, x).unsqueeze(-1)


def sample_policy_evaluation_data(
    A: np.ndarray,
    B: np.ndarray,
    Q: np.ndarray,
    R: np.ndarray,
    K_policy: np.ndarray,
    num_samples: int,
    state_std: float,
    seed: int = 0,
):
    rng = np.random.default_rng(seed)
    n = A.shape[0]
    x = rng.normal(0.0, state_std, size=(num_samples, n))
    u = -(x @ K_policy.T)
    x_next = x @ A.T + u @ B.T
    stage_cost = np.sum((x @ Q) * x, axis=1, keepdims=True) + np.sum((u @ R) * u, axis=1, keepdims=True)
    return x, u, x_next, stage_cost


def train_model_free_state_value_critic(
    A: np.ndarray,
    B: np.ndarray,
    Q: np.ndarray,
    R: np.ndarray,
    K_policy: np.ndarray,
    epochs: int = 1200,
    lr: float = 1e-2,
    batch_size: int = 256,
    num_samples: int = 4000,
    state_std: float = 2.0,
    seed: int = 0,
):
    """
    Model-free policy evaluation for a fixed policy u = -Kx.

    The critic parameters are updated by gradient descent on a Bellman residual:
        V(x) ≈ stage_cost + V(x_next)

    There is no separate policy-improvement step here because this method learns
    only a state-value function for a fixed controller.
    """
    shuffle_gen = configure_torch_reproducibility(seed)
    x, u, x_next, stage_cost = sample_policy_evaluation_data(
        A, B, Q, R, K_policy, num_samples, state_std, seed=seed
    )

    x_t = torch.tensor(x, dtype=torch.float32)
    x_next_t = torch.tensor(x_next, dtype=torch.float32)
    stage_cost_t = torch.tensor(stage_cost, dtype=torch.float32)

    critic = ValueKernelMatrix(state_dim=A.shape[0])
    optimizer = torch.optim.Adam(critic.parameters(), lr=lr)

    history = []
    N = x_t.shape[0]
    for ep in range(1, epochs + 1):
        shuffle_gen.manual_seed(seed + ep)
        perm = torch.randperm(N, generator=shuffle_gen)
        epoch_loss = 0.0
        for i in range(0, N, batch_size):
            idx = perm[i:i + batch_size]
            xb = x_t[idx]
            xnb = x_next_t[idx]
            cb = stage_cost_t[idx]

            target = cb + critic(xnb).detach()
            pred = critic(xb)
            loss = torch.mean((pred - target) ** 2)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            epoch_loss += float(loss.item())
        history.append(epoch_loss)

    with torch.no_grad():
        P = critic.value_matrix().cpu().numpy()

    return {
        "P": P,
        "history": history,
    }
