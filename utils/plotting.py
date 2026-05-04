from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt


def plot_method_vs_optimal(sim_method: dict, sim_optimal: dict, method_label: str, output_path: Path):
    fig, axes = plt.subplots(2, 1, figsize=(10, 8), sharex=True)

    t_opt, x_opt, u_opt = sim_optimal["t"], sim_optimal["x"], sim_optimal["u"]
    t_m, x_m, u_m = sim_method["t"], sim_method["x"], sim_method["u"]

    lw = 3.5

    ax_state = axes[0]
    ax_state.plot(t_opt, x_opt[:, 0], color="red", label="position (Ground Truth LQR)", linewidth=lw)
    ax_state.plot(t_m, x_m[:, 0], "--", color="blue", alpha=0.85, label=f"position ({method_label})", linewidth=lw)
    ax_state.plot(t_opt, x_opt[:, 1], color="black", label="velocity (Ground Truth LQR)", linewidth=lw)
    ax_state.plot(t_m, x_m[:, 1], "--", color="green", alpha=0.85, label=f"velocity ({method_label})", linewidth=lw)
    ax_state.set_ylabel("position / velocity")
    ax_state.set_title(f"{method_label} vs ground-truth optimal discrete-time LQR")

    axes[1].step(t_opt[:-1], u_opt[:, 0], where="post", color="red", label="Ground Truth LQR", linewidth=lw)
    axes[1].step(t_m[:-1], u_m[:, 0], "--", where="post", color="blue", label=method_label, linewidth=lw)
    axes[1].set_ylabel("control")
    axes[1].set_xlabel("time [s]")

    for ax in axes:
        ax.grid(True)
        ax.legend()

    plt.tight_layout()
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_value_function_comparison_along_trajectory(
    sim_optimal: dict,
    P_optimal: np.ndarray,
    P_estimated: np.ndarray,
    method_label: str,
    output_path: Path,
):
    t = sim_optimal["t"]
    x = sim_optimal["x"]
    v_opt = np.einsum("bi,ij,bj->b", x, P_optimal, x)
    v_est = np.einsum("bi,ij,bj->b", x, P_estimated, x)

    plt.figure(figsize=(10, 5))
    plt.plot(t, v_opt, "--", linewidth=3.5, label="Optimal Value")
    plt.plot(t, v_est, "-.", linewidth=3.5, label=method_label)
    plt.xlabel("time [s]")
    plt.ylabel("V(x)")
    plt.title(f"{method_label} vs optimal value along optimal trajectory")
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close()
