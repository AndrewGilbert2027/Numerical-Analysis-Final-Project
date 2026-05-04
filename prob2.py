"""
Problem 2.1: Forward Euler FDM reference solution for the 1D heat equation.

    u_t = nu * u_xx   on (0,1) x (0, 0.5]
    u(x, 0) = sin(pi x) + 0.5 sin(3 pi x)
    u(0, t) = u(1, t) = 0
    nu = 0.01

Exact solution:
    u(x, t) = exp(-nu pi^2 t) sin(pi x) + 0.5 exp(-9 nu pi^2 t) sin(3 pi x)
"""
import numpy as np
import matplotlib.pyplot as plt


nu = 0.01
L = 1.0
T = 0.5
dx = 1.0 / 64


def exact(x, t):
    return (np.exp(-nu * np.pi**2 * t) * np.sin(np.pi * x)
            + 0.5 * np.exp(-9 * nu * np.pi**2 * t) * np.sin(3 * np.pi * x))


def forward_euler_heat(dx, nu, T, r_target=0.5, exact_r=False, nyquist_seed=0.0):
    """Forward Euler on u_t = nu u_xx with Dirichlet BC.

    Returns x, t_arr, U (Nt+1, Nx+1), dt, r.

    By default dt is chosen so Nt*dt == T (final r <= r_target). With
    exact_r=True, dt = r_target*dx^2/nu (final r == r_target, simulation
    slightly overshoots T) -- useful when CFL is being violated on purpose.

    nyquist_seed: amplitude of a (-1)^i perturbation added to the interior
    of the IC. At r > 0.5 the Nyquist mode has amplification |1 - 4r| > 1,
    so a small seed grows visibly without waiting for round-off."""
    Nx = int(round(L / dx))
    x = np.linspace(0, L, Nx + 1)

    if exact_r:
        dt = r_target * dx**2 / nu
        Nt = int(np.ceil(T / dt))
    else:
        dt_max = r_target * dx**2 / nu
        Nt = int(np.ceil(T / dt_max))
        dt = T / Nt
    r = nu * dt / dx**2

    U = np.zeros((Nt + 1, Nx + 1))
    U[0] = np.sin(np.pi * x) + 0.5 * np.sin(3 * np.pi * x)
    if nyquist_seed != 0.0:
        U[0, 1:-1] += nyquist_seed * (-1.0) ** np.arange(Nx - 1)

    for n in range(Nt):
        U[n + 1, 1:-1] = U[n, 1:-1] + r * (U[n, 2:] - 2 * U[n, 1:-1] + U[n, :-2])

    t_arr = np.linspace(0, Nt * dt, Nt + 1) if exact_r else np.linspace(0, T, Nt + 1)
    return x, t_arr, U, dt, r



"""DISCLAIMER: THIS OUTPUT CODE WAS WRITTEN WITH THE HELP OF CLAUDE.s"""
if __name__ == "__main__":
    x, t_arr, U, dt, r = forward_euler_heat(dx, nu, T)
    Nx, Nt = len(x) - 1, len(t_arr) - 1

    print(f"dx = {dx:.6f}")
    print(f"dt = {dt:.8f}")
    print(f"r  = nu*dt/dx^2 = {r:.6f}   (need r <= 0.5)")
    print(f"Nx = {Nx}, Nt = {Nt}")

    # (b) L2 error at t = T
    u_num_final = U[-1]
    u_ex_final = exact(x, T)
    l2_err = np.sqrt(dx * np.sum((u_num_final - u_ex_final) ** 2))
    print(f"\nL2 error at t = {T}: {l2_err:.6e}")

    # (c) Heatmap of the numerical solution
    X, Tm = np.meshgrid(x, t_arr)
    plt.figure(figsize=(8, 5))
    c = plt.pcolormesh(X, Tm, U, shading='auto', cmap='viridis')
    plt.colorbar(c, label='u(x, t)')
    plt.xlabel('x'); plt.ylabel('t')
    plt.title(f'Forward Euler FDM: heat equation (r = {r:.4f})')
    plt.tight_layout()

    # Slice comparison at final time for sanity
    plt.figure(figsize=(6, 4))
    plt.plot(x, u_ex_final, 'k-', lw=2, label='Exact')
    plt.plot(x, u_num_final, 'r--', lw=1.5, label='Forward Euler')
    plt.xlabel('x'); plt.ylabel(f'u(x, t={T})')
    plt.title(f'Solution at t = {T}   (L2 err = {l2_err:.3e})')
    plt.legend(); plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()
