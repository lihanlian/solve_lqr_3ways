# Discrete-Time LQR on a 2D Double Integrator

This project compares:

## Model-based methods
1. Ground-truth discrete-time LQR from the Riccati equation
2. Matrix-form policy iteration
3. Matrix-form value iteration

## Model-free methods
4. Model-free quadratic **value** critic for **policy evaluation**
5. Model-free quadratic **Q** critic for **greedy policy improvement**

System settings:

- `dt = 0.02`
- `T = 5.0 s`
- state `x = [position, velocity]`
- continuous-time double integrator, discretized with zero-order hold

## Key interpretation

- Undiscounted (`gamma = 1`): `policy_improvement(...)` in `lqr/standard/pi_vi.py` is
  `K = (R + B^T P B)^(-1) B^T P A`.
- Discounted (`0 < gamma < 1`): model-based ground truth, policy iteration, and value iteration use
  `lqr/discounted/pi_vi.py` (scaled ARE and Riccati map). Pass `--gamma` on the command line.
- The model-free **value** critic does **not** produce a new controller by itself; it evaluates a fixed policy.
  With `--gamma < 1`, model-free critics use discounted backups (`+ γ V(x')` / `+ γ Q(x',·)`).
- The model-free **Q** critic does support a greedy policy update through the learned quadratic kernel blocks.
- `lqr/discounted/b_only_pi_vi.py` implements discounted **policy iteration** and **value iteration**
  using only **B**, **R**, **γ**, and simulated transitions (no **A** in the update formulas).
  The code is split into modular steps (`policy_evaluation_td`, `policy_improvement_b_only`, etc.).
  Run: `python -m lqr.discounted.b_only_pi_vi` (module has no CLI; use `main.py` for experiments).

## Files

- `main.py`
- `config.py`
- `utils/system_definition.py`
- `lqr/standard/pi_vi.py`
- `lqr/discounted/pi_vi.py`
- `lqr/standard/value_learning.py`
- `lqr/standard/q_learning.py`
- `lqr/discounted/value_learning.py`
- `lqr/discounted/q_learning.py`
- `lqr/discounted/b_only_pi_vi.py`
- `utils/simulation.py`
- `utils/plotting.py`

## Outputs

Figures and `terminal_summary.json` are written under `results/gamma_<value>/` (for example `results/gamma_1`,
`results/gamma_0.9`):

- `policy_iteration_vs_optimal.png`
- `value_iteration_vs_optimal.png`
- `model_free_q_vs_optimal.png`
- `model_free_value_function_vs_optimal.png`
- `b_only_pi_vs_optimal.png` (only when `--gamma < 1`)
- `b_only_vi_vs_optimal.png` (only when `--gamma < 1`)
- `terminal_summary.json`

## Run

```bash
python main.py
python main.py --gamma 0.9
```
