"""
Problem 1.1: Classical numerical solution of
    du/dt = -5 u + 5 cos(t) - sin(t),    t in [0, 5],   u(0) = 0
with exact solution u(t) = cos(t) - exp(-5 t).
"""
import numpy as np
import matplotlib.pyplot as plt


def f(t, u):
    return -5.0 * u + 5.0 * np.cos(t) - np.sin(t)


def euler_step(t, u, h):
    return u + h * f(t, u)


def runge_kutta_4_step(t, u, h):
    k1 = f(t, u)
    k2 = f(t + h / 2, u + (h / 2) * k1)
    k3 = f(t + h / 2, u + (h / 2) * k2)
    k4 = f(t + h, u + h * k3)
    return u + (h / 6) * (k1 + 2 * k2 + 2 * k3 + k4)


def integrate(method, h, t_end=5.0, u0=0.0):
    """
    Shoot solution with chosen method.
    """
    n_steps = int(round(t_end / h))
    t = np.linspace(0.0, t_end, n_steps + 1)
    u = np.zeros(n_steps + 1)
    u[0] = u0
    step_fn = euler_step if method == 'euler' else runge_kutta_4_step
    for i in range(n_steps):
        u[i + 1] = step_fn(t[i], u[i], h)
    return t, u


def true_solution(t):
    return np.cos(t) - np.exp(-5.0 * t)


def plot_solution(t, u_num, label, h):
    plt.figure(figsize=(8, 5))
    t_dense = np.linspace(0, 5, 1000)
    plt.plot(t_dense, true_solution(t_dense), 'k-', lw=2, label='Exact')
    plt.plot(t, u_num, 'r--', lw=1.2, label=f'{label} (h={h})')
    plt.xlabel('t'); plt.ylabel('u(t)')
    plt.title(f'{label} approximation, h={h}')
    plt.legend(); plt.grid(True, alpha=0.3)
    plt.tight_layout()



"""DISCLAIMER: OUTPUT CODE WRITTEN WITH THE HELP OF CLAUDE."""
if __name__ == "__main__":
    # (a), (b): plot at h = 0.01
    h_plot = 0.01
    t_e, u_e = integrate('euler', h_plot)
    t_r, u_r = integrate('runge_kutta_4', h_plot)
    plot_solution(t_e, u_e, 'Forward Euler', h_plot)
    plot_solution(t_r, u_r, 'RK4', h_plot)

    # (c): convergence table
    step_sizes = [0.01, 0.005, 0.001]
    e_errs, r_errs = [], []
    for h in step_sizes:
        t_e, u_e = integrate('euler', h)
        t_r, u_r = integrate('runge_kutta_4', h)
        e_errs.append(float(np.max(np.abs(u_e - true_solution(t_e)))))
        r_errs.append(float(np.max(np.abs(u_r - true_solution(t_r)))))

    print("\nProblem 1.1(c) convergence table")
    print("=" * 80)
    print(f"{'h':<10}{'Euler error':<18}{'Euler order':<14}{'RK4 error':<18}{'RK4 order':<14}")
    print("-" * 80)
    for i, h in enumerate(step_sizes):
        if i == 0:
            print(f"{h:<10.4f}{e_errs[i]:<18.6e}{'--':<14}{r_errs[i]:<18.6e}{'--':<14}")
        else:
            ratio = step_sizes[i - 1] / step_sizes[i]
            e_order = np.log(e_errs[i - 1] / e_errs[i]) / np.log(ratio)
            r_order = np.log(r_errs[i - 1] / r_errs[i]) / np.log(ratio)
            print(f"{h:<10.4f}{e_errs[i]:<18.6e}{e_order:<14.4f}"
                  f"{r_errs[i]:<18.6e}{r_order:<14.4f}")
    print("=" * 80)
    print("Expected:  Euler O(h^1),  RK4 O(h^4).")

    plt.show()
