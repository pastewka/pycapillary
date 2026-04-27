# pycapillary

Python implementation of the dimensionally-reduced phase-field capillary model
described in the companion Julia package
[`capillary-adhesion`](../capillary-adhesion).

The model approximates the meniscus between two surfaces (parallel plates or
self-affine rough interfaces) by minimising the phase-field energy functional

$$
I_\varepsilon[u] = \int_\omega \Bigl[
  g(x)\,C(\sigma)\,\tfrac{1}{\beta[W]}\,
  \bigl(\varepsilon|\nabla u|^2 + W(u)/\varepsilon\bigr)
  + 2\sigma\, u
\Bigr]\,\mathrm{d}x
$$

subject to a volume constraint $\langle a, u\rangle = V^*$ and box bounds
$0 \le u \le 1$. Here

- $u(x)\in[0,1]$ is the liquid-phase indicator,
- $g(x)\ge 0$ is the gap field between the two surfaces,
- $W(u)=u^2(1-u)^2$ is the double-well potential ($\beta[W]=\tfrac{1}{3}$),
- $\sigma=-\cos\theta$ encodes the contact angle via Young–Dupré,
- $C(\sigma)=\tfrac{1}{2}\sqrt{1-\sigma^2}+\arcsin(\sigma)/(2\sigma)$ is the
  capillary integral.

## Installation

```bash
# Install NuMPI (provides the projected L-BFGS solver)
pip install NuMPI

# Install pycapillary in editable mode
pip install -e .
```

## Quick start

```python
import numpy as np
from pycapillary import (
    compute_C, compute_volume_gradient, droplet_initial,
    phase_field_energy, phase_field_gradient, solve_volume_constrained,
)

Nx, Ny = 64, 64
l, eps, z = 1.0, 2.0, 5.0
sigma = -np.cos(np.radians(60))    # θ = 60°
C_sigma = compute_C(sigma)

g = np.full((Nx, Ny), z)           # uniform gap (parallel plates)
vol_frac = 0.20
vol_target = vol_frac * z * Nx * Ny * l**2
vol_grad = compute_volume_gradient(g, l, l)

u0 = droplet_initial(Nx, Ny, l, eps, vol_frac)

u, lam, kkt = solve_volume_constrained(
    lambda u: phase_field_energy(u, g, eps, l, l, sigma, C_sigma),
    lambda u: phase_field_gradient(u, g, eps, l, l, sigma, C_sigma),
    vol_grad, u0, vol_target,
)

print(f"Laplace pressure λ = {lam:.4f},  KKT residual = {kkt:.2e}")
```

## API

| Function | Description |
|---|---|
| `compute_C(sigma)` | Capillary integral $C(\sigma)$ |
| `phase_field_energy(u, g, eps, lx, ly, sigma, C_sigma)` | Phase-field energy (P1 FEM, centroid quadrature) |
| `phase_field_gradient(u, g, eps, lx, ly, sigma, C_sigma)` | Exact analytic gradient of the energy |
| `compute_volume(u, g, lx, ly)` | Volume functional $V[u]=\int u\,g\,\mathrm{d}x$ |
| `compute_volume_gradient(g, lx, ly)` | Gradient of $V$ w.r.t. $u$ |
| `solve_volume_constrained(...)` | Projected L-BFGS solver (wraps NuMPI) |
| `droplet_initial(Nx, Ny, l, eps, vol_frac)` | Smart initial condition: droplet / stripe / void |
| `square_initial(Nx, Ny, l, eps, vol_frac)` | Square-droplet initial condition (Julia-compatible) |

### `solve_volume_constrained`

```python
u, lam, kkt = solve_volume_constrained(
    energy_fn,      # callable: u_vec → float
    gradient_fn,    # callable: u_vec → ndarray
    vol_grad,       # 1-D weight vector a (from compute_volume_gradient)
    u0,             # initial phase field (1-D)
    vol_target,     # target volume V*
    contact=None,   # optional bool mask: nodes forced to u = 0
    g_tol=1e-5,     # KKT convergence tolerance (∞-norm)
    max_iter=500,   # maximum iterations
    lbfgs_memory=10,
    verbose=False,
)
```

Returns `(u, lambda, kkt_residual)` where `lambda` is the Laplace-pressure
multiplier and `kkt_residual` is the final ∞-norm of the box-masked
tangent-projected gradient.

## Discretisation

P1 (piecewise-linear) FEM on a periodic rectangular grid. Each pixel $(i,j)$
is split into two triangles along the $(i+1,j)\to(i,j+1)$ diagonal,
matching the Julia reference implementation:

```
(i,j+1) ──── (i+1,j+1)
   │         /  │
   │  T1  /     │
   │    /    T0 │
(i,j) ──── (i+1,j)
```

One-point centroid quadrature is used per triangle. The gradient is the
**exact analytic adjoint** of the energy (not automatic differentiation);
it is verified against finite differences in the test suite.

## Parallel-plates example

```bash
cd examples
python parallel_plates.py
```

The script sweeps over eight volume fractions on a 64×64 grid and saves two
figures:

- `parallel_plates.png` — phase-field snapshots at φ = 0.20, 0.45, 0.80
  (droplet, stripe, void).
- `parallel_plates_lambda.png` — Laplace pressure λ vs. φ, showing the
  expected plateau at λ = 2σ/z in the stripe regime.

Three topological regimes emerge as φ increases:

| φ range | Shape | λ |
|---|---|---|
| φ < 1/π ≈ 0.318 | Circular droplet | decreasing toward 2σ/z |
| 1/π < φ < 1−1/π | Periodic stripe | 2σ/z (flat interface, κ = 0) |
| φ > 1−1/π ≈ 0.682 | Circular void in liquid | below 2σ/z |

## Solver

The volume constraint $\langle a, u\rangle = V^*$ is linear in $u$, so the
Lagrange multiplier $\lambda = \langle a,\nabla E\rangle/\langle a,a\rangle$
is available in closed form at every iterate. This makes a single-loop
projected quasi-Newton method (no augmented-Lagrangian outer loop) exact and
efficient. The optimisation is delegated to
[NuMPI](https://github.com/IMTEK-Simulation/NuMPI)'s `l_bfgs_projected`.

## License

MIT — see [LICENSE.md](LICENSE.md).
