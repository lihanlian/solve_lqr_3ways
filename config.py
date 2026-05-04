import numpy as np

DT = 0.02
T_FINAL = 5.0

Q = np.diag([10.0, 1.0])
R = np.array([[0.1]])

X0 = np.array([1.0, 0.0])

MAX_ITERS = 500
TOL = 1e-12

POLICY_ITERATION_K0 = np.array([[8.0, 4.0]])
VALUE_ITERATION_P0 = np.zeros((2, 2))

TORCH_SEED = 42
# Upper bound on training epochs; training stops early when Q-kernel and gain barely change.
MODEL_FREE_EPOCHS = 50000
MODEL_FREE_TOL = 1e-8
MODEL_FREE_LR = 3e-3
MODEL_FREE_BATCH_SIZE = 256
MODEL_FREE_NUM_SAMPLES = 4000
STATE_SAMPLE_STD = 2.0
ACTION_SAMPLE_STD = 8.0
