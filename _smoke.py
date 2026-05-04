"""Smoke test: run bonus.py logic with a tiny epoch budget."""
import torch
import bonus as B

x_data, t_data, u_data = B.make_observations()
print(f"observations: {len(x_data)}")

torch.manual_seed(42)
m_ad = B.InverseHeatPINN(nu_init=0.005).to(B.device)
B.train_inverse(m_ad, lambda m: B.compute_loss_inverse_ad(m, x_data, t_data, u_data),
                epochs=200, log_every=200)

torch.manual_seed(42)
m_fdm = B.InverseHeatPINN(nu_init=0.005).to(B.device)
B.train_inverse(m_fdm, lambda m: B.compute_loss_inverse_fdm(m, x_data, t_data, u_data),
                epochs=200, log_every=200)

print(f"[OK] AD final nu = {m_ad.nu.item():.5f}, FDM final nu = {m_fdm.nu.item():.5f}")
