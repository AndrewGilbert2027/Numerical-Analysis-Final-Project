# PINN Final Project — EN 553.481/681 Numerical Analysis

Physics-Informed Neural Networks (PINNs) for the IVP

    du/dt = -5u + 5 cos(t) - sin(t),   t in [0, 5],   u(0) = 0

and the 1D heat equation

    u_t = nu * u_xx,   x in (0, 1),   t in (0, 0.5],   nu = 0.01,
    u(x, 0) = sin(pi x) + 0.5 sin(3 pi x),  u(0, t) = u(1, t) = 0,

with classical references (Forward Euler, RK4, FD), and a side-by-side
comparison between an automatic-differentiation (AD) loss and a
finite-difference (FDM) loss for the residual.

## Environment

- Python 3.10+
- PyTorch (CUDA recommended, CPU works), numpy, matplotlib

The code was developed and tested in a conda environment named `rlvr`:

    conda create -n rlvr python=3.10 numpy matplotlib
    conda activate rlvr
    pip install torch        # follow https://pytorch.org/ for the right CUDA build

## How to run

Run each script from the project root.

| Command                  | Solves                                            | Approx. runtime (GPU) |
|--------------------------|---------------------------------------------------|-----------------------|
| `python prob1.py`        | Problem 1.1 (Euler + RK4 + convergence table)     | < 1 s                 |
| `python prob2.py`        | Problem 2.1 (FD reference for the heat equation)  | < 1 s                 |
| `python starter_code.py` | Problems 1.2, 1.3, 1.4, 2.2, 2.3, 2.4, and 3(a)   | ~10 min               |
| `python prob3.py`        | Problems 3(b), 3(c)                               | ~10–20 min            |
| `python bonus.py`        | Bonus inverse problem (recover nu)                | ~1–2 min              |

`starter_code.py` and `prob3.py` open a number of matplotlib windows; close
each window to advance.

## Where each problem is solved

| Problem  | What                                                | File                               |
|----------|-----------------------------------------------------|------------------------------------|
| 1.1(a)   | Forward Euler, h = 0.01, plot vs exact              | `prob1.py`                         |
| 1.1(b)   | RK4, h = 0.01, plot vs exact                        | `prob1.py`                         |
| 1.1(c)   | Convergence table for h in {0.01, 0.005, 0.001}     | `prob1.py`                         |
| 1.2(a)   | `compute_loss_ode_ad`                               | `starter_code.py`                  |
| 1.2(b)   | Train AD-PINN (10k epochs), plot, max error         | `starter_code.py` (main)           |
| 1.3(a)   | `compute_loss_ode_fdm`                              | `starter_code.py`                  |
| 1.3(b)   | Train FDM-PINN, eps = 1e-3, same reports            | `starter_code.py` (main)           |
| 1.4(a)   | AD-PINN vs FDM-PINN (ODE) comparison table          | `starter_code.py` (main)           |
| 1.4(b)   | Epsilon sweep for ODE FDM-PINN, log-log plot        | `starter_code.py` (main)           |
| 2.1(a-c) | Forward Euler FD, dx = 1/64, r = 0.5, L2 error, heatmap | `prob2.py`                     |
| 2.2(a)   | `compute_loss_heat_ad`                              | `starter_code.py`                  |
| 2.2(b)   | Train heat AD-PINN (20k epochs), heatmaps, rel L2   | `starter_code.py` (main)           |
| 2.3(a)   | `compute_loss_heat_fdm`                             | `starter_code.py`                  |
| 2.3(b)   | Train heat FDM-PINN, eps = 1e-3, same reports       | `starter_code.py` (main)           |
| 2.4(a)   | Heat AD vs FDM comparison table                     | `starter_code.py` (main)           |
| 2.4(b)   | Epsilon sweep for heat FDM-PINN                     | `starter_code.py` (main)           |
| 2.4(c)   | Forward Euler FD with r = 0.6 (CFL violated)        | `starter_code.py` (main, inline)   |
| 3(a)     | Cross-method error summary                          | `starter_code.py` (main, end)      |
| 3(b)     | Collocation-point sweep (Nr) for both problems      | `prob3.py`                         |
| 3(c)     | Network-size sweep (2L,16N) and (5L,64N)            | `prob3.py`                         |
| 3(d)     | Discussion paragraph                                | (in the report PDF)                |
| Bonus    | Inverse problem — recover nu via AD and FDM         | `bonus.py`                         |

## Implementation notes

- The four PINN loss functions in `starter_code.py`
  (`compute_loss_ode_ad`, `compute_loss_ode_fdm`, `compute_loss_heat_ad`,
  `compute_loss_heat_fdm`) accept optional `N` / `N_r` keyword arguments
  so `prob3.py` can vary the collocation count without redefining them.
- Section 2.4(c) builds the unstable Forward Euler scheme inline (rather
  than calling `prob2.forward_euler_heat`) so r is exactly 0.6, matching
  the PDF spec. A small Nyquist-mode perturbation (1e-6) is added to the
  initial condition so the unstable mode (|amplification| = 1.4) grows
  visibly within t in [0, 0.5] instead of waiting for round-off to seed it.
- `bonus.py` carries `nu` as an `nn.Parameter` so Adam updates it with the
  network weights. Initial guess is `nu = 0.005` (half of the true value)
  to demonstrate recovery rather than a noise-sized perturbation.

## Repository

Code and report are hosted at:

    https://github.com/AndrewGilbert2027/Numerical-Analysis-Final-Project.git
    

## File index

- `prob1.py` — Problem 1.1 classical methods
- `prob2.py` — Problem 2.1 classical FD reference
- `starter_code.py` — PINN definitions, loss functions, and the main driver
  for Problems 1.2–2.4 plus Section 3(a)
- `prob3.py` — Section 3(b) and 3(c) sweeps
- `bonus.py` — bonus inverse problem
- `final_projects.pdf` — assignment specification
- `README.md` — this file
