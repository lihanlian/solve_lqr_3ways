import os
import math

import numpy as np
import torch


def symmetrize_np(M: np.ndarray) -> np.ndarray:
    """Return the symmetric part of a NumPy matrix."""
    return 0.5 * (M + M.T)


def symmetrize_torch(M: torch.Tensor) -> torch.Tensor:
    """Return the symmetric part of a Torch matrix."""
    return 0.5 * (M + M.T)


def configure_torch_reproducibility(seed: int) -> torch.Generator:
    """
    Best-effort deterministic PyTorch setup for repeatable runs.

    Returns a dedicated Generator so call sites can control randomized ordering
    (for example batch shuffling) without depending on global RNG state.
    """
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    shuffle_gen = torch.Generator()
    shuffle_gen.manual_seed(seed)
    return shuffle_gen


def format_array(name: str, arr: np.ndarray) -> str:
    return f"{name} =\n{np.array2string(arr, precision=6, suppress_small=False)}\n"


def eig_to_pairs(vals) -> list[list[float]]:
    return [[float(v.real), float(v.imag)] for v in vals]


def results_subdir_for_gamma(gamma: float) -> str:
    """Names like results/gamma_1 or results/gamma_0.9."""
    if math.isclose(gamma, 1.0, rel_tol=0.0, abs_tol=1e-12):
        return "gamma_1"
    return f"gamma_{gamma:g}"
