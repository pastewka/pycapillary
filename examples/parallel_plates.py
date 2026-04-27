"""
Parallel-plates example: uniform gap g = z between two flat plates.

Sweeps over volume fractions and plots phase-field snapshots and the Laplace
pressure λ (the Lagrange multiplier for the volume constraint).

Physics highlights
------------------
Three regimes emerge as the liquid fraction φ increases:
  φ < 1/π  ≈ 0.318 — isolated circular droplet; λ depends on curvature
  1/π < φ < 1−1/π  — periodic stripe; λ = 2σ/g (flat interface, κ = 0)
  φ > 1−1/π ≈ 0.682 — circular void in liquid; λ increases as void shrinks

The initial condition is chosen based on φ to match the expected topology
(circle, stripe, or inverted circle), avoiding metastable configurations.

Usage
-----
    python parallel_plates.py

Dependencies: pycapillary, numpy, matplotlib
"""

import numpy as np
import matplotlib.pyplot as plt

from pycapillary import (
    compute_C,
    compute_volume,
    compute_volume_gradient,
    droplet_initial,
    phase_field_energy,
    phase_field_gradient,
    solve_volume_constrained,
)

# ---------------------------------------------------------------------------
# Parameters
# ---------------------------------------------------------------------------
Nx, Ny = 64, 64       # grid size
l = 1.0               # grid spacing (length unit)
theta_deg = 60.0      # contact angle (degrees)
eps_over_l = 2.0      # interface thickness in units of l
z_over_l = 5.0        # plate separation in units of l

theta = np.radians(theta_deg)
sigma = -np.cos(theta)           # Young–Dupré: σ = −cos θ
C_sigma = compute_C(sigma)
eps = eps_over_l * l
z = z_over_l * l

print(f"σ = {sigma:.4f},  C(σ) = {C_sigma:.4f}")
print(f"Grid: {Nx}×{Ny},  ε/l = {eps_over_l},  z/l = {z_over_l}")
print(f"Droplet→stripe transition at φ = 1/π ≈ {1/np.pi:.3f}")
print()

# Uniform gap for parallel plates
g = np.full((Nx, Ny), z)
vol_grad = compute_volume_gradient(g, l, l)

def energy_fn(u_vec):
    return phase_field_energy(u_vec, g, eps, l, l, sigma, C_sigma)

def gradient_fn(u_vec):
    return phase_field_gradient(u_vec, g, eps, l, l, sigma, C_sigma)

# ---------------------------------------------------------------------------
# Sweep over volume fractions
# ---------------------------------------------------------------------------
# Volume fractions are chosen to stay clear of the droplet–stripe transition
# at φ = 1/π ≈ 0.318 and the stripe–void transition at φ = 1 − 1/π ≈ 0.682.
vol_fractions = [0.10, 0.20, 0.35, 0.45, 0.55, 0.65, 0.80, 0.90]

results = []

print(f"{'φ':>5}  {'energy':>12}  {'λ':>10}  {'|V−V*|':>10}  {'KKT':>10}")
print("-" * 55)

for vol_frac in vol_fractions:
    vol_target = vol_frac * z * Nx * Ny * l**2

    u0 = droplet_initial(Nx, Ny, l, eps, vol_frac)

    u, lam, residual = solve_volume_constrained(
        energy_fn,
        gradient_fn,
        vol_grad,
        u0,
        vol_target,
        g_tol=1e-5,
        max_iter=2000,
        verbose=False,
    )

    vol_actual = compute_volume(u, g, l, l)
    energy = energy_fn(u)

    results.append(
        dict(
            vol_frac=vol_frac,
            u=u,
            lam=lam,
            residual=residual,
            energy=energy,
            vol_target=vol_target,
            vol_actual=vol_actual,
        )
    )

    print(
        f"{vol_frac:5.2f}  {energy:12.4e}  {lam:10.4f}"
        f"  {abs(vol_actual - vol_target):10.2e}  {residual:10.2e}"
    )

# ---------------------------------------------------------------------------
# Plot: phase-field snapshots
# ---------------------------------------------------------------------------
snapshot_fracs = [0.20, 0.45, 0.80]   # droplet, stripe, void
fig, axes = plt.subplots(1, 3, figsize=(12, 4))

for ax, frac in zip(axes, snapshot_fracs):
    r = next(r for r in results if abs(r["vol_frac"] - frac) < 1e-9)
    u_field = r["u"].reshape(Nx, Ny)
    im = ax.imshow(
        u_field.T,
        origin="lower",
        extent=[0, Nx * l, 0, Ny * l],
        vmin=0,
        vmax=1,
        cmap="Blues",
    )
    ax.set_title(f"φ = {frac:.2f},  λ = {r['lam']:.3f}")
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    plt.colorbar(im, ax=ax, label="u")

fig.suptitle(
    f"Parallel plates  θ = {theta_deg:.0f}°,  z/l = {z_over_l:.0f},  ε/l = {eps_over_l:.0f}"
)
plt.tight_layout()
plt.savefig("parallel_plates.png", dpi=150)
print("\nSaved parallel_plates.png")

# ---------------------------------------------------------------------------
# Plot: Laplace pressure vs volume fraction
# ---------------------------------------------------------------------------
fig2, ax2 = plt.subplots(figsize=(6, 4))
vf = [r["vol_frac"] for r in results]
lam_vals = [r["lam"] for r in results]

ax2.plot(vf, lam_vals, "o-", label="simulation")
ax2.axhline(2 * sigma / z, color="r", linestyle="--",
            label=f"stripe: 2σ/z = {2*sigma/z:.3f}")
ax2.axhline(0, color="k", linewidth=0.5, linestyle=":")
ax2.set_xlabel("Volume fraction φ")
ax2.set_ylabel("Laplace pressure λ")
ax2.set_title(f"θ = {theta_deg:.0f}°,  z/l = {z_over_l:.0f}")
ax2.legend()
plt.tight_layout()
plt.savefig("parallel_plates_lambda.png", dpi=150)
print("Saved parallel_plates_lambda.png")

plt.show()
