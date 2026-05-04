"""
Starter Code: PINN Final Project
EN 553.481/681 Numerical Analysis
"""
import time
import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt

from prob1 import integrate as ode_integrate, true_solution as ode_true
from prob2 import forward_euler_heat, exact as heat_exact_fn

torch.manual_seed(42)
np.random.seed(42)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

class PINN(nn.Module):
    def __init__(self, input_dim, hidden_dim, num_layers, output_dim=1):
        super().__init__()
        layers = [nn.Linear(input_dim, hidden_dim), nn.Tanh()]
        for _ in range(num_layers - 1):
            layers += [nn.Linear(hidden_dim, hidden_dim), nn.Tanh()]
        layers.append(nn.Linear(hidden_dim, output_dim))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)

def train_pinn(model, loss_fn, epochs, lr=1e-3, log_every=2000):
    """Train a PINN model.
    Returns: (loss_history, wall_clock_time_seconds)
    """
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    loss_history = []
    t_start = time.time()
    for epoch in range(1, epochs + 1):
        optimizer.zero_grad()
        loss = loss_fn(model)
        loss.backward()
        optimizer.step()
        loss_history.append(loss.item())
        if epoch % log_every == 0:
            print(f"  Epoch {epoch}/{epochs}, Loss = {loss.item():.6e}")
    wall_time = time.time() - t_start
    print(f"  Training time: {wall_time:.1f}s")
    return loss_history, wall_time

def plot_loss_curve(loss_history, title="Training Loss"):
    plt.figure(figsize=(6, 4))
    plt.semilogy(loss_history)
    plt.xlabel("Epoch"); plt.ylabel("Loss")
    plt.title(title); plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()

def plot_ode_comparison(model, exact_fn, t_range=(0, 5), label="PINN"):
    t = torch.linspace(*t_range, 1000, device=device).unsqueeze(1)
    with torch.no_grad():
        u_pred = model(t).cpu().numpy().flatten()
    t_np = t.cpu().numpy().flatten()
    u_ex = exact_fn(t_np)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].plot(t_np, u_ex, 'k-', lw=2, label='Exact')
    axes[0].plot(t_np, u_pred, 'r--', lw=1.5, label=label)
    axes[0].set_xlabel('t'); axes[0].set_ylabel('u(t)')
    axes[0].legend(); axes[0].grid(True, alpha=0.3)
    axes[0].set_title(f'{label} vs Exact')

    err = np.abs(u_pred - u_ex)
    axes[1].plot(t_np, err, 'b-')
    axes[1].set_xlabel('t'); axes[1].set_ylabel('|error|')
    axes[1].set_title(f'Pointwise Error (max = {err.max():.4e})')
    axes[1].grid(True, alpha=0.3)
    plt.tight_layout()
    print(f"  Max absolute error: {err.max():.6e}")
    plt.show()
    return err.max()

def plot_heat_comparison(model, exact_fn, label="PINN"):
    """Plot PINN vs exact for heat eq. Returns relative L2 error."""
    Ntest = 100
    x = np.linspace(0, 1, Ntest)
    t = np.linspace(0, 0.5, Ntest)
    X, T = np.meshgrid(x, t)
    xt = np.column_stack([X.ravel(), T.ravel()])
    xt_t = torch.tensor(xt, dtype=torch.float32, device=device)
    with torch.no_grad():
        u_pred = model(xt_t).cpu().numpy().reshape(Ntest, Ntest)
    u_ex = exact_fn(X, T)
    err = np.abs(u_pred - u_ex)
    rel_l2 = np.sqrt(np.sum((u_pred - u_ex)**2)) / np.sqrt(np.sum(u_ex**2))

    fig, axes = plt.subplots(1, 3, figsize=(16, 4))
    c0 = axes[0].pcolormesh(X, T, u_pred, shading='auto', cmap='viridis')
    axes[0].set_xlabel('x'); axes[0].set_ylabel('t')
    axes[0].set_title(f'{label} Prediction'); plt.colorbar(c0, ax=axes[0])
    c1 = axes[1].pcolormesh(X, T, u_ex, shading='auto', cmap='viridis')
    axes[1].set_xlabel('x'); axes[1].set_ylabel('t')
    axes[1].set_title('Exact Solution'); plt.colorbar(c1, ax=axes[1])
    c2 = axes[2].pcolormesh(X, T, err, shading='auto', cmap='hot')
    axes[2].set_xlabel('x'); axes[2].set_ylabel('t')
    axes[2].set_title(f'|Error| (rel L2 = {rel_l2:.4e})'); plt.colorbar(c2, ax=axes[2])
    plt.tight_layout()
    print(f"  Relative L2 error: {rel_l2:.6e}")
    plt.show()
    return rel_l2

# =============================================================
# TODO: Implement these four loss functions
# =============================================================

def compute_loss_ode_ad(model, N=500):
    # Randomly sample N points in the domain (0,5) for t, and compute the PINN loss using autograd.
    t = torch.rand(N, 1, device=device) * 5.0
    t.requires_grad_(True)

    u = model(t)

    # du/dt via autograd
    du_dt = torch.autograd.grad(
        u, t,
        grad_outputs=torch.ones_like(u),
        create_graph=True,   
    )[0]

    # PDE residual: du/dt + 5u - 5cos(t) + sin(t) = 0
    residual = du_dt + 5.0 * u - 5.0 * torch.cos(t) + torch.sin(t)
    loss_pde = (residual ** 2).mean()

    # Initial condition u(0) = 0
    t0 = torch.zeros(1, 1, device=device)
    loss_ic = (model(t0) ** 2).mean()

    return loss_pde + 50 * loss_ic



def compute_loss_ode_fdm(model, epsilon=1e-3, N=500):
    """PINN loss for ODE using FINITE DIFFERENCES.

    Same ODE as above. Instead of autograd, approximate du/dt
    using the central difference formula:

        du/dt(t) ≈ (u(t + epsilon) - u(t - epsilon)) / (2 * epsilon)
    """
    t = torch.rand(N, 1, device=device) * 5.0
    u = model(t)
    du_dt = (model(t + epsilon) - model(t - epsilon)) / (2.0 * epsilon)

    # PDE residual: du/dt + 5u - 5cos(t) + sin(t) = 0
    residual = du_dt + 5.0 * u - 5.0 * torch.cos(t) + torch.sin(t)
    loss_pde = (residual ** 2).mean()

    # Initial condition u(0) = 0
    t0 = torch.zeros(1, 1, device=device)
    loss_ic = (model(t0) ** 2).mean()

    return loss_pde + 50 * loss_ic


def compute_loss_heat_ad(model, N_r=10_000, N_ic=200, N_bc=200):
    """PINN loss for heat equation using AUTOGRAD.

    PDE: u_t = 0.01 * u_xx  on (0,1) x (0, 0.5]
    IC:  u(x, 0) = sin(pi*x) + 0.5*sin(3*pi*x)
    BC:  u(0, t) = u(1, t) = 0
    """
    nu = 0.01

    # Interior collocation points. Differentiate w.r.t. the concatenated input
    x_int = torch.rand(N_r, 1, device=device)
    t_int = torch.rand(N_r, 1, device=device) * 0.5
    xt = torch.cat([x_int, t_int], dim=1).requires_grad_(True)

    u = model(xt)
    grads = torch.autograd.grad(
        u, xt, grad_outputs=torch.ones_like(u), create_graph=True
    )[0]
    du_dx = grads[:, 0:1]
    du_dt = grads[:, 1:2]
    grads2 = torch.autograd.grad(
        du_dx, xt, grad_outputs=torch.ones_like(du_dx), create_graph=True
    )[0]
    du_dxx = grads2[:, 0:1]

    residual = du_dt - nu * du_dxx
    loss_pde = (residual ** 2).mean()

    # Initial condition: u(x, 0) = sin(pi x) + 0.5 sin(3 pi x)
    x_ic = torch.rand(N_ic, 1, device=device)
    t_ic = torch.zeros_like(x_ic)
    u0 = torch.sin(np.pi * x_ic) + 0.5 * torch.sin(3 * np.pi * x_ic)
    u_ic_pred = model(torch.cat([x_ic, t_ic], dim=1))
    loss_ic = ((u_ic_pred - u0) ** 2).mean()

    # Boundary conditions: u(0, t) = u(1, t) = 0
    t_bc = torch.rand(N_bc, 1, device=device) * 0.5
    x_left = torch.zeros_like(t_bc)
    x_right = torch.ones_like(t_bc)
    u_left = model(torch.cat([x_left, t_bc], dim=1))
    u_right = model(torch.cat([x_right, t_bc], dim=1))
    loss_bc = (u_left ** 2).mean() + (u_right ** 2).mean()

    return loss_pde + 20.0 * loss_ic + 20.0 * loss_bc


def compute_loss_heat_fdm(model, epsilon=1e-3, N_r=10_000, N_ic=200, N_bc=200):
    """PINN loss for heat equation using fdm.

    PDE: u_t = 0.01 * u_xx  on (0,1) x (0, 0.5]
    IC:  u(x, 0) = sin(pi*x) + 0.5*sin(3*pi*x)
    BC:  u(0, t) = u(1, t) = 0
    """
    nu = 0.01

    x_int = torch.rand(N_r, 1, device=device)
    t_int = torch.rand(N_r, 1, device=device) * 0.5
    xt = torch.cat([x_int, t_int], dim=1)

    du_dt = model(torch.cat([x_int, t_int + epsilon], dim=1)) - model(torch.cat([x_int, t_int - epsilon], dim=1))
    du_dt /= 2 * epsilon
    du_dxx = model(torch.cat([x_int + epsilon, t_int], dim=1)) - 2 * model(xt) + model(torch.cat([x_int - epsilon, t_int], dim=1))
    du_dxx /= epsilon ** 2

    residual = du_dt - nu * du_dxx
    loss_pde = (residual ** 2).mean()

    # Initial condition: u(x, 0) = sin(pi x) + 0.5 sin(3 pi x)
    x_ic = torch.rand(N_ic, 1, device=device)
    t_ic = torch.zeros_like(x_ic)
    u0 = torch.sin(np.pi * x_ic) + 0.5 * torch.sin(3 * np.pi * x_ic)
    u_ic_pred = model(torch.cat([x_ic, t_ic], dim=1))
    loss_ic = ((u_ic_pred - u0) ** 2).mean()

    # Boundary conditions: u(0, t) = u(1, t) = 0
    t_bc = torch.rand(N_bc, 1, device=device) * 0.5
    x_left = torch.zeros_like(t_bc)
    x_right = torch.ones_like(t_bc)
    u_left = model(torch.cat([x_left, t_bc], dim=1))
    u_right = model(torch.cat([x_right, t_bc], dim=1))
    loss_bc = (u_left ** 2).mean() + (u_right ** 2).mean()

    return loss_pde + 20.0 * loss_ic + 20.0 * loss_bc

def exact_solution_ode(t):
    """Exact solution for the ODE du/dt = -5u + 5cos(t) - sin(t), u(0)=0."""
    return np.cos(t) - np.exp(-5*t)


def exact_solution_heat(x, t, nu=0.01):
    """Exact solution for the 1D heat equation with the given IC/BC."""
    return (np.exp(-nu * np.pi**2 * t) * np.sin(np.pi * x)
            + 0.5 * np.exp(-9 * nu * np.pi**2 * t) * np.sin(3 * np.pi * x))


"""DISCLAIMER: OUTPUT CODE AIDED BY CLAUDE AI."""
if __name__ == "__main__":
    device = 'cpu'
    if torch.cuda.is_available():
        print("CUDA is available. Using GPU.")
        torch.cuda.init()
        device = 'cuda'
    ode_exact = exact_solution_ode
    nu = 0.01
    heat_exact = lambda x, t: exact_solution_heat(x, t, nu=nu)

    # --- Problem 1.2: ODE with AD ---
    print("=" * 50)
    print("Problem 1.2: ODE PINN (Autograd)")
    print("=" * 50)
    ## Experiments for Problem 1.2: train the AD-PINN for the ODE, plot loss curve and results
    EPOCHS = 10000
    model_ode_ad = PINN(input_dim=1, hidden_dim=50, num_layers=4).to(device)
    loss_history_ode_ad, time_ode_ad = train_pinn(model_ode_ad, compute_loss_ode_ad, EPOCHS)
    plot_loss_curve(loss_history_ode_ad, title="ODE PINN (Autograd) Loss Curve")
    max_error_ode_ad = plot_ode_comparison(model_ode_ad, ode_exact, label="ODE-AD")

    # --- Problem 1.3: ODE with FDM ---
    print("\n" + "=" * 50)
    print("Problem 1.3: ODE PINN (FDM)")
    print("=" * 50)
    ## Experiments for Problem 1.3: train the FDM-PINN for the ODE, plot loss curve and results
    model_ode_fdm = PINN(input_dim=1, hidden_dim=50, num_layers=4).to(device)
    loss_history_ode_fdm, time_ode_fdm = train_pinn(model_ode_fdm, compute_loss_ode_fdm, EPOCHS)
    plot_loss_curve(loss_history_ode_fdm, title="ODE PINN (FDM) Loss Curve")
    max_error_ode_fdm = plot_ode_comparison(model_ode_fdm, ode_exact, label="ODE-FDM")

    # --- Problem 1.4(a): AD vs FDM comparison table ---
    print("\n" + "-" * 60)
    print("1.4(a) AD-PINN vs FDM-PINN (ODE)")
    print("-" * 60)
    print(f"{'Method':<10} {'Final loss':>15} {'Max error':>15} {'Time (s)':>12}")
    print(f"{'AD':<10} {loss_history_ode_ad[-1]:>15.6e} {max_error_ode_ad:>15.6e} {time_ode_ad:>12.2f}")
    print(f"{'FDM':<10} {loss_history_ode_fdm[-1]:>15.6e} {max_error_ode_fdm:>15.6e} {time_ode_fdm:>12.2f}")

    # --- Problem 1.4(b): FDM epsilon sweep ---
    print("\n" + "-" * 60)
    print("1.4(b) FDM-PINN epsilon sweep")
    print("-" * 60)
    eps_values = [1e-1, 1e-2, 1e-3, 1e-4, 1e-5]
    t_test = torch.linspace(0, 5, 1000, device=device).unsqueeze(1)
    u_ex_test = ode_exact(t_test.cpu().numpy().flatten())
    eps_errors = []
    for eps in eps_values:
        torch.manual_seed(42)
        m = PINN(input_dim=1, hidden_dim=50, num_layers=4).to(device)
        loss_fn = lambda model, e=eps: compute_loss_ode_fdm(model, epsilon=e)
        _, _ = train_pinn(m, loss_fn, EPOCHS, log_every=EPOCHS)
        with torch.no_grad():
            u_pred = m(t_test).cpu().numpy().flatten()
        err = float(np.max(np.abs(u_pred - u_ex_test)))
        eps_errors.append(err)
        print(f"  eps = {eps:.0e}   max error = {err:.6e}")

    plt.figure(figsize=(6, 4))
    plt.loglog(eps_values, eps_errors, 'o-')
    plt.xlabel(r'$\epsilon$'); plt.ylabel('Max absolute error')
    plt.title(r'FDM-PINN: max error vs. $\epsilon$')
    plt.grid(True, which='both', alpha=0.3)
    plt.tight_layout()
    plt.show()


    # --- Problem 2.2: Heat with AD ---
    print("\n" + "=" * 50)
    print("Problem 2.2: Heat PINN (Autograd)")
    print("=" * 50)
    HEAT_EPOCHS = 20_000
    model_heat_ad = PINN(input_dim=2, hidden_dim=50, num_layers=4).to(device)
    loss_history_heat_ad, time_heat_ad = train_pinn(
        model_heat_ad, compute_loss_heat_ad, HEAT_EPOCHS
    )
    plot_loss_curve(loss_history_heat_ad, title="Heat PINN (Autograd) Loss Curve")
    rel_l2_heat_ad = plot_heat_comparison(model_heat_ad, heat_exact, label="Heat-AD")

    # --- Problem 2.3: Heat with FDM ---
    print("\n" + "=" * 50)
    print("Problem 2.3: Heat PINN (FDM)")
    print("=" * 50)
    EPSILON = 1e-3
    model_heat_fdm = PINN(input_dim=2, hidden_dim=50, num_layers=4).to(device)
    loss_history_heat_fdm, time_heat_fdm = train_pinn(
        model_heat_fdm, compute_loss_heat_fdm, HEAT_EPOCHS
    )

    plot_loss_curve(loss_history_heat_fdm, title="Heat PINN (FDM) Loss Curve")
    rel_l2_heat_fdm = plot_heat_comparison(model_heat_fdm, heat_exact, label="Heat-FDM")

    # --- Problem 2.4(a): AD vs FDM heat comparison ---
    print("\n" + "-" * 60)
    print("2.4(a) AD-PINN vs FDM-PINN (Heat)")
    print("-" * 60)
    print(f"{'Method':<10} {'Final loss':>15} {'Rel L2 error':>15} {'Time (s)':>12}")
    print(f"{'AD':<10} {loss_history_heat_ad[-1]:>15.6e} {rel_l2_heat_ad:>15.6e} {time_heat_ad:>12.2f}")
    print(f"{'FDM':<10} {loss_history_heat_fdm[-1]:>15.6e} {rel_l2_heat_fdm:>15.6e} {time_heat_fdm:>12.2f}")

    # --- Problem 2.4(b): epsilon sweep for the heat FDM-PINN ---
    print("\n" + "-" * 60)
    print("2.4(b) Heat FDM-PINN epsilon sweep")
    print("-" * 60)
    eps_values_heat = [1e-1, 1e-2, 1e-3, 1e-4, 1e-5]
    Ntest = 100
    x_grid = np.linspace(0, 1, Ntest)
    t_grid = np.linspace(0, 0.5, Ntest)
    Xg, Tg = np.meshgrid(x_grid, t_grid)
    xt_test = torch.tensor(np.column_stack([Xg.ravel(), Tg.ravel()]),
                           dtype=torch.float32, device=device)
    u_ex_grid = heat_exact(Xg, Tg)
    norm_ex = float(np.sqrt(np.sum(u_ex_grid ** 2)))
    eps_l2_heat = []
    for eps in eps_values_heat:
        torch.manual_seed(42)
        m = PINN(input_dim=2, hidden_dim=50, num_layers=4).to(device)
        loss_fn = lambda model, e=eps: compute_loss_heat_fdm(model, epsilon=e)
        _, _ = train_pinn(m, loss_fn, HEAT_EPOCHS, log_every=HEAT_EPOCHS)
        with torch.no_grad():
            u_pred = m(xt_test).cpu().numpy().reshape(Ntest, Ntest)
        rel = float(np.sqrt(np.sum((u_pred - u_ex_grid) ** 2)) / norm_ex)
        eps_l2_heat.append(rel)
        print(f"  eps = {eps:.0e}   rel L2 = {rel:.6e}")

    plt.figure(figsize=(6, 4))
    plt.loglog(eps_values_heat, eps_l2_heat, 'o-')
    plt.xlabel(r'$\epsilon$'); plt.ylabel('Relative L2 error')
    plt.title(r'Heat FDM-PINN: rel L2 error vs. $\epsilon$')
    plt.grid(True, which='both', alpha=0.3)
    plt.tight_layout()
    plt.show()

    # --- Problem 2.4(c): CFL-violating Forward Euler FD reference ---
    print("\n" + "-" * 60)
    print("2.4(c) Forward Euler FD with r = 0.6 (CFL violated)")
    print("-" * 60)
    x_cfl, t_cfl, U_cfl, dt_cfl, r_cfl = forward_euler_heat(
        dx=1.0 / 64, nu=nu, T=0.5,
        r_target=0.6, exact_r=True, nyquist_seed=1e-6,
    )
    print(f"  dt = {dt_cfl:.6e}, r = {r_cfl:.4f}, Nt = {len(t_cfl) - 1}")
    print(f"  max |U| at final step: {np.max(np.abs(U_cfl[-1])):.4e}  "
          f"(exact max ~ 1.0; large value indicates blow-up)")

    Xc, Tc = np.meshgrid(x_cfl, t_cfl)
    Uc_clip = np.clip(U_cfl, -10.0, 10.0)
    plt.figure(figsize=(8, 5))
    c = plt.pcolormesh(Xc, Tc, Uc_clip, shading='auto', cmap='RdBu_r',
                       vmin=-2, vmax=2)
    plt.colorbar(c, label='u(x, t) (clipped to [-2, 2])')
    plt.xlabel('x'); plt.ylabel('t')
    plt.title(f'Forward Euler FD, r = {r_cfl:.2f} (unstable)')
    plt.tight_layout()
    plt.show()

    # --- Section 3(a): cross-method error summary ---
    print("\n" + "=" * 70)
    print("Section 3(a): Error summary across methods")
    print("=" * 70)
    h_ref = 0.01
    t_e, u_e = ode_integrate('euler', h_ref)
    t_r, u_r = ode_integrate('runge_kutta_4', h_ref)
    err_euler = float(np.max(np.abs(u_e - ode_true(t_e))))
    err_rk4 = float(np.max(np.abs(u_r - ode_true(t_r))))
    x_h, _, U_h, _, _ = forward_euler_heat(dx=1.0 / 64, nu=nu, T=0.5, r_target=0.5)
    u_ex_T = heat_exact_fn(x_h, 0.5)
    fd_l2 = float(np.sqrt(np.sum((U_h[-1] - u_ex_T) ** 2)) / np.sqrt(np.sum(u_ex_T ** 2)))


    print(f"{'Method':<12}{'Problem':<8}{'Error':>15}   Notes")
    print("-" * 70)
    print(f"{'Euler':<12}{'ODE':<8}{err_euler:>15.4e}   max |u - u_ex|, h=0.01")
    print(f"{'RK4':<12}{'ODE':<8}{err_rk4:>15.4e}   max |u - u_ex|, h=0.01")
    print(f"{'AD-PINN':<12}{'ODE':<8}{max_error_ode_ad:>15.4e}   max |u - u_ex|")
    print(f"{'FDM-PINN':<12}{'ODE':<8}{max_error_ode_fdm:>15.4e}   max |u - u_ex|, eps=1e-3")
    print(f"{'FD':<12}{'Heat':<8}{fd_l2:>15.4e}   rel L2 at t=T, r=0.5")
    print(f"{'AD-PINN':<12}{'Heat':<8}{rel_l2_heat_ad:>15.4e}   rel L2 on 100x100 grid")
    print(f"{'FDM-PINN':<12}{'Heat':<8}{rel_l2_heat_fdm:>15.4e}   rel L2, eps=1e-3")

    print("\nDone! All plots saved.")
