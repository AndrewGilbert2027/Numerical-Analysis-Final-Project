"""
Problem 3 (b, c): collocation-point sweep and network-size sweep
for AD-PINN and FDM-PINN, on both the ODE and heat problems.
"""
import numpy as np
import matplotlib.pyplot as plt
import torch

from starter_code import (
    PINN, train_pinn,
    compute_loss_ode_ad, compute_loss_ode_fdm,
    compute_loss_heat_ad, compute_loss_heat_fdm,
    exact_solution_ode, exact_solution_heat,
)

torch.manual_seed(42)
np.random.seed(42)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

ODE_EPOCHS = 10_000
HEAT_EPOCHS = 20_000


def ode_max_error(model, n_test=1000):
    """
    Return the max error on grid compared to exact solution.
    """
    t = torch.linspace(0, 5, n_test, device=device).unsqueeze(1)
    with torch.no_grad():
        u_pred = model(t).cpu().numpy().flatten()
    u_ex = exact_solution_ode(t.cpu().numpy().flatten())
    return float(np.max(np.abs(u_pred - u_ex)))


def heat_rel_l2(model, n_test=100):
    """
    Compute the relative L2 error on a mesh compared to exact solution.
    """
    x = np.linspace(0, 1, n_test)
    t = np.linspace(0, 0.5, n_test)
    X, T = np.meshgrid(x, t)
    xt = torch.tensor(np.column_stack([X.ravel(), T.ravel()]),
                      dtype=torch.float32, device=device)
    with torch.no_grad():
        u_pred = model(xt).cpu().numpy().reshape(n_test, n_test)
    u_ex = exact_solution_heat(X, T)
    return float(np.sqrt(np.sum((u_pred - u_ex) ** 2)) / np.sqrt(np.sum(u_ex ** 2)))


# ---------- 3(b) collocation-point sweep ----------
ODE_NRS = [100, 500, 2000, 10_000]
HEAT_NRS = [500, 2_000, 10_000, 50_000]


def run_ode_collocation_sweep():
    """
    Run the sample sweep for ODE.
    """
    ad_errs, fdm_errs = [], []
    for nr in ODE_NRS:
        torch.manual_seed(42)
        m_ad = PINN(1, 50, 4).to(device)
        loss_fn_ad = lambda m, n=nr: compute_loss_ode_ad(m, N=n)
        train_pinn(m_ad, loss_fn_ad, ODE_EPOCHS, log_every=ODE_EPOCHS)
        ad_errs.append(ode_max_error(m_ad))

        torch.manual_seed(42)
        m_fdm = PINN(1, 50, 4).to(device)
        loss_fn_fdm = lambda m, n=nr: compute_loss_ode_fdm(m, epsilon=1e-3, N=n)
        train_pinn(m_fdm, loss_fn_fdm, ODE_EPOCHS, log_every=ODE_EPOCHS)
        fdm_errs.append(ode_max_error(m_fdm))
        print(f"  ODE Nr={nr:>6}: AD err={ad_errs[-1]:.4e}, FDM err={fdm_errs[-1]:.4e}")
    return ad_errs, fdm_errs


def run_heat_collocation_sweep():
    """
    Run the sample sweep for Heat equation.
    """
    ad_errs, fdm_errs = [], []
    for nr in HEAT_NRS:
        torch.manual_seed(42)
        m_ad = PINN(2, 50, 4).to(device)
        loss_fn_ad = lambda m, n=nr: compute_loss_heat_ad(m, N_r=n)
        train_pinn(m_ad, loss_fn_ad, HEAT_EPOCHS, log_every=HEAT_EPOCHS)
        ad_errs.append(heat_rel_l2(m_ad))

        torch.manual_seed(42)
        m_fdm = PINN(2, 50, 4).to(device)
        loss_fn_fdm = lambda m, n=nr: compute_loss_heat_fdm(m, epsilon=1e-3, N_r=n)
        train_pinn(m_fdm, loss_fn_fdm, HEAT_EPOCHS, log_every=HEAT_EPOCHS)
        fdm_errs.append(heat_rel_l2(m_fdm))
        print(f"  Heat Nr={nr:>6}: AD err={ad_errs[-1]:.4e}, FDM err={fdm_errs[-1]:.4e}")
    return ad_errs, fdm_errs


# ---------- 3(c) network-size sweep ----------
NET_CONFIGS = [
    ("small (2L,16N)", 2, 16),
    ("large (5L,64N)", 5, 64),
]


def run_ode_network_sweep():
    """
    Run model size sweep for ODE. 
    """
    rows = []
    for name, n_layers, hidden in NET_CONFIGS:
        torch.manual_seed(42)
        m = PINN(1, hidden, n_layers).to(device)
        _, t_ad = train_pinn(m, compute_loss_ode_ad, ODE_EPOCHS, log_every=ODE_EPOCHS)
        e_ad = ode_max_error(m)

        torch.manual_seed(42)
        m = PINN(1, hidden, n_layers).to(device)
        _, t_fdm = train_pinn(m, compute_loss_ode_fdm, ODE_EPOCHS, log_every=ODE_EPOCHS)
        e_fdm = ode_max_error(m)
        rows.append((name, e_ad, t_ad, e_fdm, t_fdm))
        print(f"  {name}: AD err={e_ad:.4e} t={t_ad:.1f}s | FDM err={e_fdm:.4e} t={t_fdm:.1f}s")
    return rows


def run_heat_network_sweep():
    """
    Run model size sweep for Heat equation.
    """
    rows = []
    for name, n_layers, hidden in NET_CONFIGS:
        torch.manual_seed(42)
        m = PINN(2, hidden, n_layers).to(device)
        _, t_ad = train_pinn(m, compute_loss_heat_ad, HEAT_EPOCHS, log_every=HEAT_EPOCHS)
        e_ad = heat_rel_l2(m)

        torch.manual_seed(42)
        m = PINN(2, hidden, n_layers).to(device)
        _, t_fdm = train_pinn(m, compute_loss_heat_fdm, HEAT_EPOCHS, log_every=HEAT_EPOCHS)
        e_fdm = heat_rel_l2(m)
        rows.append((name, e_ad, t_ad, e_fdm, t_fdm))
        print(f"  {name}: AD err={e_ad:.4e} t={t_ad:.1f}s | FDM err={e_fdm:.4e} t={t_fdm:.1f}s")
    return rows



"""
DISCLAIMER: THIS OUTPUT CODE WAS WRITTEN USING CLAUDE.
"""
if __name__ == "__main__":
    print("\n" + "=" * 60)
    print("Problem 3(b): Collocation-point sweep — ODE")
    print("=" * 60)
    ode_ad, ode_fdm = run_ode_collocation_sweep()

    print("\n" + "=" * 60)
    print("Problem 3(b): Collocation-point sweep — Heat")
    print("=" * 60)
    heat_ad, heat_fdm = run_heat_collocation_sweep()

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].loglog(ODE_NRS, ode_ad, 'o-', label='AD')
    axes[0].loglog(ODE_NRS, ode_fdm, 's--', label='FDM')
    axes[0].set_xlabel(r'$N_r$'); axes[0].set_ylabel('max abs error')
    axes[0].set_title('ODE: error vs. $N_r$')
    axes[0].legend(); axes[0].grid(True, which='both', alpha=0.3)

    axes[1].loglog(HEAT_NRS, heat_ad, 'o-', label='AD')
    axes[1].loglog(HEAT_NRS, heat_fdm, 's--', label='FDM')
    axes[1].set_xlabel(r'$N_r$'); axes[1].set_ylabel('relative L2 error')
    axes[1].set_title('Heat: error vs. $N_r$')
    axes[1].legend(); axes[1].grid(True, which='both', alpha=0.3)
    plt.tight_layout()
    plt.savefig('prob3b_collocation_sweep.png', dpi=120)
    plt.show()

    print("\n" + "=" * 60)
    print("Problem 3(c): Network-size sweep — ODE")
    print("=" * 60)
    ode_rows = run_ode_network_sweep()

    print("\n" + "=" * 60)
    print("Problem 3(c): Network-size sweep — Heat")
    print("=" * 60)
    heat_rows = run_heat_network_sweep()

    print("\n  ODE results")
    print(f"  {'Network':<22} {'AD err':>12} {'AD t (s)':>10} {'FDM err':>12} {'FDM t (s)':>10}")
    for name, e_ad, t_ad, e_fdm, t_fdm in ode_rows:
        print(f"  {name:<22} {e_ad:>12.4e} {t_ad:>10.1f} {e_fdm:>12.4e} {t_fdm:>10.1f}")

    print("\n  Heat results")
    print(f"  {'Network':<22} {'AD err':>12} {'AD t (s)':>10} {'FDM err':>12} {'FDM t (s)':>10}")
    for name, e_ad, t_ad, e_fdm, t_fdm in heat_rows:
        print(f"  {name:<22} {e_ad:>12.4e} {t_ad:>10.1f} {e_fdm:>12.4e} {t_fdm:>10.1f}")
