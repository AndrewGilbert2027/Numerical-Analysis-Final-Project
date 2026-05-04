"""
Bonus: inverse problem for the 1D heat equation.

Treat the diffusivity nu as unknown and recover it from N_data = 50 noisy
observations of the exact solution (sigma = 0.01). Train both an AD-PINN and
an FDM-PINN, and report the relative error |nu_recovered - nu_true| / nu_true
for each.
"""
import time

import numpy as np
import torch
import torch.nn as nn
import matplotlib.pyplot as plt

from starter_code import PINN, exact_solution_heat


torch.manual_seed(42)
np.random.seed(42)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")


NU_TRUE = 0.01
N_DATA = 50
SIGMA = 0.01


class InverseHeatPINN(nn.Module):
    """PINN whose forward returns u_theta(x,t) and which carries a learnable nu."""

    def __init__(self, hidden_dim=50, num_layers=4, nu_init=0.005):
        super().__init__()
        self.net = PINN(input_dim=2, hidden_dim=hidden_dim,
                        num_layers=num_layers, output_dim=1)
        self.nu = nn.Parameter(torch.tensor(float(nu_init)))

    def forward(self, xt):
        return self.net(xt)


def make_observations(n_data=N_DATA, sigma=SIGMA, seed=0):
    """Sample n_data random (x, t) points and add Gaussian noise to the exact
    solution at those points."""
    rng = np.random.default_rng(seed)
    x_obs = rng.uniform(0.0, 1.0, n_data)
    t_obs = rng.uniform(0.0, 0.5, n_data)
    u_clean = exact_solution_heat(x_obs, t_obs, nu=NU_TRUE)
    u_noisy = u_clean + sigma * rng.standard_normal(n_data)
    to_t = lambda a: torch.tensor(a.reshape(-1, 1), dtype=torch.float32, device=device)
    return to_t(x_obs), to_t(t_obs), to_t(u_noisy)


def _ic_bc_data_terms(model, x_data, t_data, u_data, N_ic, N_bc):
    """Shared IC + BC + data losses for both AD and FDM variants."""
    x_ic = torch.rand(N_ic, 1, device=device)
    t_ic = torch.zeros_like(x_ic)
    u0 = torch.sin(np.pi * x_ic) + 0.5 * torch.sin(3 * np.pi * x_ic)
    loss_ic = ((model(torch.cat([x_ic, t_ic], dim=1)) - u0) ** 2).mean()

    t_bc = torch.rand(N_bc, 1, device=device) * 0.5
    u_left = model(torch.cat([torch.zeros_like(t_bc), t_bc], dim=1))
    u_right = model(torch.cat([torch.ones_like(t_bc), t_bc], dim=1))
    loss_bc = (u_left ** 2).mean() + (u_right ** 2).mean()

    u_data_pred = model(torch.cat([x_data, t_data], dim=1))
    loss_data = ((u_data_pred - u_data) ** 2).mean()
    return loss_ic, loss_bc, loss_data


def compute_loss_inverse_ad(model, x_data, t_data, u_data,
                            N_r=10_000, N_ic=200, N_bc=200, lambda_data=100.0):
    nu = model.nu

    x_int = torch.rand(N_r, 1, device=device)
    t_int = torch.rand(N_r, 1, device=device) * 0.5
    xt = torch.cat([x_int, t_int], dim=1).requires_grad_(True)

    u = model(xt)
    grads = torch.autograd.grad(u, xt, grad_outputs=torch.ones_like(u), create_graph=True)[0]
    du_dx, du_dt = grads[:, 0:1], grads[:, 1:2]
    grads2 = torch.autograd.grad(du_dx, xt, grad_outputs=torch.ones_like(du_dx), create_graph=True)[0]
    du_dxx = grads2[:, 0:1]

    residual = du_dt - nu * du_dxx
    loss_pde = (residual ** 2).mean()

    loss_ic, loss_bc, loss_data = _ic_bc_data_terms(model, x_data, t_data, u_data, N_ic, N_bc)
    return loss_pde + 20.0 * loss_ic + 20.0 * loss_bc + lambda_data * loss_data


def compute_loss_inverse_fdm(model, x_data, t_data, u_data,
                             epsilon=1e-3, N_r=10_000, N_ic=200, N_bc=200,
                             lambda_data=100.0):
    nu = model.nu

    x_int = torch.rand(N_r, 1, device=device)
    t_int = torch.rand(N_r, 1, device=device) * 0.5
    xt = torch.cat([x_int, t_int], dim=1)

    du_dt = (model(torch.cat([x_int, t_int + epsilon], dim=1))
             - model(torch.cat([x_int, t_int - epsilon], dim=1))) / (2.0 * epsilon)
    du_dxx = (model(torch.cat([x_int + epsilon, t_int], dim=1))
              - 2.0 * model(xt)
              + model(torch.cat([x_int - epsilon, t_int], dim=1))) / (epsilon ** 2)

    residual = du_dt - nu * du_dxx
    loss_pde = (residual ** 2).mean()

    loss_ic, loss_bc, loss_data = _ic_bc_data_terms(model, x_data, t_data, u_data, N_ic, N_bc)
    return loss_pde + 20.0 * loss_ic + 20.0 * loss_bc + lambda_data * loss_data


def train_inverse(model, loss_fn, epochs, lr=1e-3, log_every=2000):
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    loss_history, nu_history = [], []
    t_start = time.time()
    for epoch in range(1, epochs + 1):
        optimizer.zero_grad()
        loss = loss_fn(model)
        loss.backward()
        optimizer.step()
        loss_history.append(loss.item())
        nu_history.append(float(model.nu.item()))
        if epoch % log_every == 0:
            print(f"  epoch {epoch}/{epochs}, loss = {loss.item():.4e}, "
                  f"nu = {model.nu.item():.6f}")
    wall = time.time() - t_start
    print(f"  training time: {wall:.1f}s,  final nu = {model.nu.item():.6f}")
    return loss_history, nu_history, wall


if __name__ == "__main__":
    EPOCHS = 20_000

    x_data, t_data, u_data = make_observations()
    print(f"Generated {len(x_data)} noisy observations  (sigma = {SIGMA})")

    print("\n" + "=" * 60)
    print("Inverse AD-PINN  (recovering nu)")
    print("=" * 60)
    torch.manual_seed(42)
    model_ad = InverseHeatPINN(nu_init=0.005).to(device)
    loss_fn_ad = lambda m: compute_loss_inverse_ad(m, x_data, t_data, u_data)
    loss_ad, nu_ad, time_ad = train_inverse(model_ad, loss_fn_ad, EPOCHS)
    nu_ad_final = float(model_ad.nu.item())
    rel_err_ad = abs(nu_ad_final - NU_TRUE) / NU_TRUE

    print("\n" + "=" * 60)
    print("Inverse FDM-PINN  (recovering nu)")
    print("=" * 60)
    torch.manual_seed(42)
    model_fdm = InverseHeatPINN(nu_init=0.005).to(device)
    loss_fn_fdm = lambda m: compute_loss_inverse_fdm(m, x_data, t_data, u_data, epsilon=1e-3)
    loss_fdm, nu_fdm, time_fdm = train_inverse(model_fdm, loss_fn_fdm, EPOCHS)
    nu_fdm_final = float(model_fdm.nu.item())
    rel_err_fdm = abs(nu_fdm_final - NU_TRUE) / NU_TRUE

    print("\n" + "=" * 60)
    print("Bonus: inverse problem results")
    print("=" * 60)
    print(f"  true       nu = {NU_TRUE:.6f}")
    print(f"  AD  recovered = {nu_ad_final:.6f}    rel err = {rel_err_ad:.4e}    time = {time_ad:.1f}s")
    print(f"  FDM recovered = {nu_fdm_final:.6f}    rel err = {rel_err_fdm:.4e}    time = {time_fdm:.1f}s")

    # nu evolution over training
    plt.figure(figsize=(8, 5))
    plt.plot(nu_ad, label='AD',  color='C0')
    plt.plot(nu_fdm, label='FDM', color='C1', linestyle='--')
    plt.axhline(NU_TRUE, color='k', linestyle=':', label=r'true $\nu$')
    plt.xlabel('epoch'); plt.ylabel(r'recovered $\nu$')
    plt.title('Inverse problem: diffusivity over training')
    plt.legend(); plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig('bonus_nu_evolution.png', dpi=120)

    # Loss curves
    plt.figure(figsize=(8, 5))
    plt.semilogy(loss_ad,  label='AD',  color='C0')
    plt.semilogy(loss_fdm, label='FDM', color='C1', linestyle='--')
    plt.xlabel('epoch'); plt.ylabel('loss')
    plt.title('Inverse problem: training loss')
    plt.legend(); plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()
