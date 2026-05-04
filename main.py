import argparse
import json
import math
from pathlib import Path

import numpy as np

from config import (
    DT,
    T_FINAL,
    MAX_ITERS,
    TOL,
    X0,
    Q,
    R,
    POLICY_ITERATION_K0,
    VALUE_ITERATION_P0,
    TORCH_SEED,
    MODEL_FREE_EPOCHS,
    MODEL_FREE_TOL,
    MODEL_FREE_LR,
    MODEL_FREE_BATCH_SIZE,
    MODEL_FREE_NUM_SAMPLES,
    STATE_SAMPLE_STD,
    ACTION_SAMPLE_STD,
)
from lqr.standard import pi_vi as pi_vi_standard
from lqr.standard.q_learning import (
    train_model_free_state_action_critic as train_q_learning,
)
from lqr.standard.value_learning import (
    train_model_free_state_value_critic as train_value_learning,
)
from lqr.discounted.b_only_pi_vi import (
    discounted_policy_iteration_b_only,
    discounted_value_iteration_b_only,
)
from utils.system_definition import get_discrete_double_integrator
from lqr.discounted import pi_vi as pi_vi_discounted
from lqr.discounted.value_learning import (
    train_model_free_state_value_critic as train_value_learning_discounted,
)
from lqr.discounted.q_learning import (
    train_model_free_state_action_critic as train_q_learning_discounted,
)
from utils.simulation import rollout_closed_loop, total_quadratic_cost
from utils.plotting import (
    plot_method_vs_optimal,
    plot_value_function_comparison_along_trajectory,
)
from utils.util import eig_to_pairs, format_array, results_subdir_for_gamma


def main(gamma: float = 1.0):
    results_dir = Path("results") / results_subdir_for_gamma(gamma)
    results_dir.mkdir(parents=True, exist_ok=True)

    A_d, B_d = get_discrete_double_integrator(DT)

    # Regular (undiscounted) LQR branch.
    if math.isclose(gamma, 1.0, rel_tol=0.0, abs_tol=1e-12):
        ground_truth = pi_vi_standard.solve_ground_truth_lqr(A_d, B_d, Q, R)
        pi_result = pi_vi_standard.policy_iteration(
            A_d,
            B_d,
            Q,
            R,
            K0=POLICY_ITERATION_K0,
            max_iters=MAX_ITERS,
            tol=TOL,
        )
        vi_result = pi_vi_standard.value_iteration(
            A_d,
            B_d,
            Q,
            R,
            P0=VALUE_ITERATION_P0,
            max_iters=MAX_ITERS,
            tol=TOL,
        )
    # Discounted LQR branch.
    else:
        ground_truth = pi_vi_discounted.solve_ground_truth_lqr(
            A_d, B_d, Q, R, gamma
        )
        pi_result = pi_vi_discounted.policy_iteration(
            A_d,
            B_d,
            Q,
            R,
            K0=POLICY_ITERATION_K0,
            gamma=gamma,
            max_iters=MAX_ITERS,
            tol=TOL,
        )
        vi_result = pi_vi_discounted.value_iteration(
            A_d,
            B_d,
            Q,
            R,
            P0=VALUE_ITERATION_P0,
            gamma=gamma,
            max_iters=MAX_ITERS,
            tol=TOL,
        )

    # Regular (undiscounted) model-free branch.
    if math.isclose(gamma, 1.0, rel_tol=0.0, abs_tol=1e-12):
        value_learning_result = train_value_learning(
            A_d,
            B_d,
            Q,
            R,
            K_policy=ground_truth["K"],
            epochs=MODEL_FREE_EPOCHS,
            lr=MODEL_FREE_LR,
            batch_size=MODEL_FREE_BATCH_SIZE,
            num_samples=MODEL_FREE_NUM_SAMPLES,
            state_std=STATE_SAMPLE_STD,
            seed=TORCH_SEED,
        )
        q_learning_result = train_q_learning(
            A_d,
            B_d,
            Q,
            R,
            max_epochs=MODEL_FREE_EPOCHS,
            tol=MODEL_FREE_TOL,
            lr=MODEL_FREE_LR,
            batch_size=MODEL_FREE_BATCH_SIZE,
            num_samples=MODEL_FREE_NUM_SAMPLES,
            state_std=STATE_SAMPLE_STD,
            action_std=ACTION_SAMPLE_STD,
            seed=TORCH_SEED,
        )
        b_only_pi_result = None
        b_only_vi_result = None
    # Discounted model-free branch, including B-only methods.
    else:
        value_learning_result = train_value_learning_discounted(
            A_d,
            B_d,
            Q,
            R,
            K_policy=ground_truth["K"],
            gamma=gamma,
            epochs=MODEL_FREE_EPOCHS,
            lr=MODEL_FREE_LR,
            batch_size=MODEL_FREE_BATCH_SIZE,
            num_samples=MODEL_FREE_NUM_SAMPLES,
            state_std=STATE_SAMPLE_STD,
            seed=TORCH_SEED,
        )
        q_learning_result = train_q_learning_discounted(
            A_d,
            B_d,
            Q,
            R,
            gamma=gamma,
            max_epochs=MODEL_FREE_EPOCHS,
            tol=MODEL_FREE_TOL,
            lr=MODEL_FREE_LR,
            batch_size=MODEL_FREE_BATCH_SIZE,
            num_samples=MODEL_FREE_NUM_SAMPLES,
            state_std=STATE_SAMPLE_STD,
            action_std=ACTION_SAMPLE_STD,
            seed=TORCH_SEED,
        )

        def _transition(x: np.ndarray, u: np.ndarray) -> np.ndarray:
            return A_d @ x + B_d @ u

        b_only_pi_result = discounted_policy_iteration_b_only(
            B_d,
            Q,
            R,
            gamma,
            _transition,
            K0=POLICY_ITERATION_K0,
            n_state=A_d.shape[0],
            num_samples=min(MODEL_FREE_NUM_SAMPLES, 2000),
            state_std=STATE_SAMPLE_STD,
            # max_outer_iters=min(MAX_ITERS, 80),
            max_outer_iters=MAX_ITERS,
            tol_K=max(TOL, 1e-6),
            seed=TORCH_SEED,
            eval_epochs=80,
            eval_lr=MODEL_FREE_LR,
            eval_batch_size=MODEL_FREE_BATCH_SIZE,
        )
        b_only_vi_result = discounted_value_iteration_b_only(
            B_d,
            Q,
            R,
            gamma,
            _transition,
            K0=POLICY_ITERATION_K0,
            n_state=A_d.shape[0],
            num_samples=min(MODEL_FREE_NUM_SAMPLES, 2000),
            state_std=STATE_SAMPLE_STD,
            # max_outer_iters=min(MAX_ITERS, 80),
            max_outer_iters=MAX_ITERS,
            tol_K=max(TOL, 1e-6),
            seed=TORCH_SEED,
            eval_epochs=80,
            eval_lr=MODEL_FREE_LR,
            eval_batch_size=MODEL_FREE_BATCH_SIZE,
        )

    controllers = {
        "Ground Truth LQR": ground_truth["K"],
        "Policy Iteration": pi_result["K"],
        "Value Iteration": vi_result["K"],
        "Q Learning": q_learning_result["K"],
    }
    # Include B-only policy-iteration controller for discounted runs.
    if b_only_pi_result is not None:
        controllers["B-Only Discounted PI"] = b_only_pi_result["K"]
    # Include B-only value-iteration controller for discounted runs.
    if b_only_vi_result is not None:
        controllers["B-Only Discounted VI"] = b_only_vi_result["K"]

    simulations = {}
    for label, K in controllers.items():
        sim = rollout_closed_loop(A_d, B_d, K, X0, DT, T_FINAL)
        sim["total_cost"] = total_quadratic_cost(sim["x"], sim["u"], Q, R)
        simulations[label] = sim

    plot_method_vs_optimal(
        simulations["Policy Iteration"],
        simulations["Ground Truth LQR"],
        "Policy Iteration",
        results_dir / "policy_iteration_vs_optimal.png",
    )
    plot_method_vs_optimal(
        simulations["Value Iteration"],
        simulations["Ground Truth LQR"],
        "Value Iteration",
        results_dir / "value_iteration_vs_optimal.png",
    )
    plot_method_vs_optimal(
        simulations["Q Learning"],
        simulations["Ground Truth LQR"],
        "Q Learning",
        results_dir / "model_free_q_vs_optimal.png",
    )
    # Plot B-only PI only when gamma < 1.
    if b_only_pi_result is not None:
        plot_method_vs_optimal(
            simulations["B-Only Discounted PI"],
            simulations["Ground Truth LQR"],
            "B-Only Discounted PI",
            results_dir / "b_only_pi_vs_optimal.png",
        )
    # Plot B-only VI only when gamma < 1.
    if b_only_vi_result is not None:
        plot_method_vs_optimal(
            simulations["B-Only Discounted VI"],
            simulations["Ground Truth LQR"],
            "B-Only Discounted VI",
            results_dir / "b_only_vi_vs_optimal.png",
        )
    mf_value_label = (
        "State Value Learning (discounted)"
        if not math.isclose(gamma, 1.0, rel_tol=0.0, abs_tol=1e-12)
        else "State Value Learning"
    )
    plot_value_function_comparison_along_trajectory(
        simulations["Ground Truth LQR"],
        ground_truth["P"],
        value_learning_result["P"],
        mf_value_label,
        results_dir / "model_free_value_function_vs_optimal.png",
    )

    summary = {
        "config": {
            "gamma": float(gamma),
            "dt": DT,
            "T_final": T_FINAL,
            "x0": X0.tolist(),
            "Q": Q.tolist(),
            "R": R.tolist(),
        },
        "discrete_system": {
            "A_d": A_d.tolist(),
            "B_d": B_d.tolist(),
        },
        "ground_truth": {
            "P": ground_truth["P"].tolist(),
            "K": ground_truth["K"].tolist(),
            "eig_closed_loop": eig_to_pairs(ground_truth["eig_closed_loop"]),
            "total_cost": float(simulations["Ground Truth LQR"]["total_cost"]),
        },
        "policy_iteration": {
            "P": pi_result["P"].tolist(),
            "K": pi_result["K"].tolist(),
            "iterations": int(pi_result["iterations"]),
            "converged": bool(pi_result["converged"]),
            "last_delta_P": float(pi_result["last_delta_P"]),
            "last_delta_K": float(pi_result["last_delta_K"]),
            "eig_closed_loop": eig_to_pairs(pi_result["eig_closed_loop"]),
            "total_cost": float(simulations["Policy Iteration"]["total_cost"]),
        },
        "value_iteration": {
            "P": vi_result["P"].tolist(),
            "K": vi_result["K"].tolist(),
            "iterations": int(vi_result["iterations"]),
            "converged": bool(vi_result["converged"]),
            "last_delta_P": float(vi_result["last_delta_P"]),
            "last_delta_K": float(vi_result["last_delta_K"]),
            "eig_closed_loop": eig_to_pairs(vi_result["eig_closed_loop"]),
            "total_cost": float(simulations["Value Iteration"]["total_cost"]),
        },
        "model_free_state_value_critic": {
            "P": value_learning_result["P"].tolist(),
            "P_error_fro_vs_ground_truth": float(np.linalg.norm(value_learning_result["P"] - ground_truth["P"], ord="fro")),
            "final_loss": float(value_learning_result["history"][-1]),
        },
        "model_free_state_action_critic": {
            "S": q_learning_result["S"].tolist(),
            "K": q_learning_result["K"].tolist(),
            "K_error_fro_vs_ground_truth": float(np.linalg.norm(q_learning_result["K"] - ground_truth["K"], ord="fro")),
            "eig_closed_loop": eig_to_pairs(np.linalg.eigvals(A_d - B_d @ q_learning_result["K"])),
            "total_cost": float(simulations["Q Learning"]["total_cost"]),
            "epochs": int(q_learning_result["epochs"]),
            "converged": bool(q_learning_result["converged"]),
            "last_delta_S": float(q_learning_result["last_delta_S"]),
            "last_delta_K": float(q_learning_result["last_delta_K"]),
            "final_loss": float(q_learning_result["history"][-1]),
        },
    }
    # Save B-only PI summary only when gamma < 1.
    if b_only_pi_result is not None:
        summary["b_only_discounted_policy_iteration"] = {
            "P": b_only_pi_result["P"].tolist(),
            "K": b_only_pi_result["K"].tolist(),
            "K_error_fro_vs_ground_truth": float(
                np.linalg.norm(b_only_pi_result["K"] - ground_truth["K"], ord="fro")
            ),
            "iterations": int(b_only_pi_result["iterations"]),
            "converged": bool(b_only_pi_result["converged"]),
            "last_delta_K": float(b_only_pi_result["last_delta_K"]),
            "eig_closed_loop": eig_to_pairs(
                np.linalg.eigvals(A_d - B_d @ b_only_pi_result["K"])
            ),
            "total_cost": float(simulations["B-Only Discounted PI"]["total_cost"]),
        }
    # Save B-only VI summary only when gamma < 1.
    if b_only_vi_result is not None:
        summary["b_only_discounted_value_iteration"] = {
            "P": b_only_vi_result["P"].tolist(),
            "K": b_only_vi_result["K"].tolist(),
            "K_error_fro_vs_ground_truth": float(
                np.linalg.norm(b_only_vi_result["K"] - ground_truth["K"], ord="fro")
            ),
            "iterations": int(b_only_vi_result["iterations"]),
            "converged": bool(b_only_vi_result["converged"]),
            "last_delta_P": float(b_only_vi_result["last_delta_P"]),
            "last_delta_K": float(b_only_vi_result["last_delta_K"]),
            "eig_closed_loop": eig_to_pairs(
                np.linalg.eigvals(A_d - B_d @ b_only_vi_result["K"])
            ),
            "total_cost": float(simulations["B-Only Discounted VI"]["total_cost"]),
        }

    with open(results_dir / "terminal_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("=" * 72)
    print("DISCRETE-TIME 2D DOUBLE INTEGRATOR LQR COMPARISON")
    print("=" * 72)
    print(
        f"gamma = {gamma} (when gamma < 1: discounted model-based LQR, discounted model-free critics, B-only PI)"
    )
    print(f"dt = {DT}, T_final = {T_FINAL}, x0 = {X0}")
    print()
    print(format_array("A_d", A_d))
    print(format_array("B_d", B_d))

    print("-" * 72)
    print("GROUND TRUTH LQR")
    print("-" * 72)
    print(format_array("P*", ground_truth["P"]))
    print(format_array("K*", ground_truth["K"]))
    print(f"Closed-loop eigenvalues = {ground_truth['eig_closed_loop']}")
    print(f"Total rollout cost = {simulations['Ground Truth LQR']['total_cost']:.10f}")
    print()

    print("-" * 72)
    print("POLICY ITERATION")
    print("-" * 72)
    print(format_array("P_PI", pi_result["P"]))
    print(format_array("K_PI", pi_result["K"]))
    print(f"Iterations = {pi_result['iterations']}")
    print(f"Converged = {pi_result['converged']}")
    print(f"Last ||ΔP||_F = {pi_result['last_delta_P']:.3e}")
    print(f"Last ||ΔK||_F = {pi_result['last_delta_K']:.3e}")
    print(f"Closed-loop eigenvalues = {pi_result['eig_closed_loop']}")
    print(f"Total rollout cost = {simulations['Policy Iteration']['total_cost']:.10f}")
    print(f"||P_PI - P*||_F = {np.linalg.norm(pi_result['P'] - ground_truth['P'], ord='fro'):.3e}")
    print(f"||K_PI - K*||_F = {np.linalg.norm(pi_result['K'] - ground_truth['K'], ord='fro'):.3e}")
    print()

    print("-" * 72)
    print("VALUE ITERATION")
    print("-" * 72)
    print(format_array("P_VI", vi_result["P"]))
    print(format_array("K_VI", vi_result["K"]))
    print(f"Iterations = {vi_result['iterations']}")
    print(f"Converged = {vi_result['converged']}")
    print(f"Last ||ΔP||_F = {vi_result['last_delta_P']:.3e}")
    print(f"Last ||ΔK||_F = {vi_result['last_delta_K']:.3e}")
    print(f"Closed-loop eigenvalues = {vi_result['eig_closed_loop']}")
    print(f"Total rollout cost = {simulations['Value Iteration']['total_cost']:.10f}")
    print(f"||P_VI - P*||_F = {np.linalg.norm(vi_result['P'] - ground_truth['P'], ord='fro'):.3e}")
    print(f"||K_VI - K*||_F = {np.linalg.norm(vi_result['K'] - ground_truth['K'], ord='fro'):.3e}")
    print()

    print("-" * 72)
    print("STATE VALUE LEARNING")
    print("-" * 72)
    print(format_array("P_VALUE", value_learning_result["P"]))
    print(f"Final training loss = {value_learning_result['history'][-1]:.6e}")
    print(f"||P_VALUE - P*||_F = {np.linalg.norm(value_learning_result['P'] - ground_truth['P'], ord='fro'):.3e}")
    print()

    print("-" * 72)
    print("Q LEARNING")
    print("-" * 72)
    print(format_array("S_Q", q_learning_result["S"]))
    print(format_array("K_Q", q_learning_result["K"]))
    print(f"Epochs run = {q_learning_result['epochs']}")
    print(f"Converged = {q_learning_result['converged']}")
    print(f"Last ||ΔS||_F = {q_learning_result['last_delta_S']:.3e}")
    print(f"Last ||ΔK||_F = {q_learning_result['last_delta_K']:.3e}")
    print(f"Final training loss = {q_learning_result['history'][-1]:.6e}")
    print(f"||K_Q - K*||_F = {np.linalg.norm(q_learning_result['K'] - ground_truth['K'], ord='fro'):.3e}")
    print(f"Closed-loop eigenvalues = {np.linalg.eigvals(A_d - B_d @ q_learning_result['K'])}")
    print(f"Total rollout cost = {simulations['Q Learning']['total_cost']:.10f}")
    print()

    # Print B-only PI metrics only when gamma < 1.
    if b_only_pi_result is not None:
        print("-" * 72)
        print("B-ONLY DISCOUNTED POLICY ITERATION (B, R, γ + transitions only)")
        print("-" * 72)
        print(format_array("P_B_ONLY_PI", b_only_pi_result["P"]))
        print(format_array("K_B_ONLY_PI", b_only_pi_result["K"]))
        print(f"Outer iterations = {b_only_pi_result['iterations']}")
        print(f"Converged = {b_only_pi_result['converged']}")
        print(f"Last ||ΔK||_F = {b_only_pi_result['last_delta_K']:.3e}")
        print(
            f"||K_B_ONLY_PI - K*||_F = {np.linalg.norm(b_only_pi_result['K'] - ground_truth['K'], ord='fro'):.3e}"
        )
        print(f"Closed-loop eigenvalues = {np.linalg.eigvals(A_d - B_d @ b_only_pi_result['K'])}")
        print(f"Total rollout cost = {simulations['B-Only Discounted PI']['total_cost']:.10f}")
        print()
    # Print B-only VI metrics only when gamma < 1.
    if b_only_vi_result is not None:
        print("-" * 72)
        print("B-ONLY DISCOUNTED VALUE ITERATION (B, R, γ + transitions only)")
        print("-" * 72)
        print(format_array("P_B_ONLY_VI", b_only_vi_result["P"]))
        print(format_array("K_B_ONLY_VI", b_only_vi_result["K"]))
        print(f"Outer iterations = {b_only_vi_result['iterations']}")
        print(f"Converged = {b_only_vi_result['converged']}")
        print(f"Last ||ΔP||_F = {b_only_vi_result['last_delta_P']:.3e}")
        print(f"Last ||ΔK||_F = {b_only_vi_result['last_delta_K']:.3e}")
        print(
            f"||K_B_ONLY_VI - K*||_F = {np.linalg.norm(b_only_vi_result['K'] - ground_truth['K'], ord='fro'):.3e}"
        )
        print(f"Closed-loop eigenvalues = {np.linalg.eigvals(A_d - B_d @ b_only_vi_result['K'])}")
        print(f"Total rollout cost = {simulations['B-Only Discounted VI']['total_cost']:.10f}")
        print()

    print(f"Saved plots to: {results_dir}")
    print(f"Saved JSON summary to: {results_dir / 'terminal_summary.json'}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="LQR comparison (model-based + model-free).")
    parser.add_argument(
        "--gamma",
        type=float,
        default=1.0,
        help="Discount factor (default 1 = undiscounted). Model-based LQR, model-free critics, and B-only PI use this when gamma < 1.",
    )
    cli_args = parser.parse_args()
    g = cli_args.gamma
    # Validate CLI gamma range.
    if not (0.0 < g <= 1.0):
        parser.error("--gamma must satisfy 0 < gamma <= 1")
    main(gamma=g)
