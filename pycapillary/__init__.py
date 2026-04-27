"""
pycapillary — dimensionally-reduced phase-field capillary problem.

Solves the phase-field energy functional

    I_ε[u] = ∫_ω { g(x)·C(σ)·(1/β[W])·(ε|∇u|² + W(u)/ε) + 2σ·u } dx

subject to a volume constraint  ⟨vol_grad, u⟩ = V*  and  0 ≤ u ≤ 1.

Discretisation: P1 FEM on a periodic rectangular grid. Each pixel (i,j) is
split into two triangles along the (i+1,j)→(i,j+1) diagonal (same as the
Julia reference implementation). Centroid (1-point) quadrature is used per
triangle. Optimisation is delegated to NuMPI's projected L-BFGS solver.

Public API
----------
compute_C              : capillary integral C(σ)
phase_field_energy     : energy functional
phase_field_gradient   : exact adjoint gradient (analytic)
compute_volume         : volume functional V[u]
compute_volume_gradient: gradient of V w.r.t. u
solve_volume_constrained: volume-constrained minimisation via projected L-BFGS
square_initial         : smooth square-droplet initial condition
"""

import numpy as np
from NuMPI.Optimization import LinearConstraint, l_bfgs_projected

__all__ = [
    "compute_C",
    "phase_field_energy",
    "phase_field_gradient",
    "compute_volume",
    "compute_volume_gradient",
    "solve_volume_constrained",
    "square_initial",
    "droplet_initial",
]

# Double-well potential W(u) = u²(u-1)²  and its derivative.
# β[W] = 2∫₀¹ √W du = 1/3, so 1/β[W] = 3.
_PERIMETER_PREFACTOR = 3.0


def _W(u):
    return u**2 * (u - 1.0) ** 2


def _dW(u):
    return 2.0 * u * (u - 1.0) * (2.0 * u - 1.0)


def compute_C(sigma: float) -> float:
    """
    Capillary integral C(σ) = √(1-σ²)/2 + arcsin(σ)/(2σ).

    The Young–Dupré relation is σ = −cos θ. A Taylor expansion is used near
    σ = 0 to avoid the 0/0 singularity.
    """
    if abs(sigma) < 1e-6:
        return 1.0 - sigma**2 / 6.0
    return 0.5 * np.sqrt(1.0 - sigma**2) + np.arcsin(sigma) / (2.0 * sigma)


# ---------------------------------------------------------------------------
# FEM helpers
# ---------------------------------------------------------------------------
#
# Grid layout (one pixel, zero-based (i,j)):
#
#   (i,j+1) ──── (i+1,j+1)
#      │         / │
#      │  T1  /    │
#      │    /   T0 │
#   (i,j) ──── (i+1,j)
#
#  T0 (lower-right): vertices (i,j), (i+1,j), (i,j+1)
#      ∂u/∂x = (u[i+1,j] - u[i,j]) / lx
#      ∂u/∂y = (u[i,j+1] - u[i,j]) / ly
#      centroid u_q0 = (u[i,j] + u[i+1,j] + u[i,j+1]) / 3
#
#  T1 (upper-left): vertices (i+1,j+1), (i+1,j), (i,j+1)
#      ∂u/∂x = (u[i+1,j+1] - u[i,j+1]) / lx
#      ∂u/∂y = (u[i+1,j+1] - u[i+1,j]) / ly
#      centroid u_q1 = (u[i+1,j+1] + u[i+1,j] + u[i,j+1]) / 3
#
# Both triangles have area = lx*ly/2.
# Periodic boundary conditions: index wraps via np.roll.
#
# Arrays have shape (Nx, Ny); axis 0 = x-direction, axis 1 = y-direction.


def _roll_xp(a):
    """a[i+1, j] — periodic shift in x."""
    return np.roll(a, -1, axis=0)


def _roll_yp(a):
    """a[i, j+1] — periodic shift in y."""
    return np.roll(a, -1, axis=1)


def _roll_xpyp(a):
    """a[i+1, j+1]."""
    return np.roll(np.roll(a, -1, axis=0), -1, axis=1)


def phase_field_energy(
    u_vec: np.ndarray,
    g: np.ndarray,
    eps: float,
    lx: float,
    ly: float,
    sigma: float,
    C_sigma: float,
) -> float:
    """
    Phase-field energy via P1 FEM with centroid quadrature.

    Parameters
    ----------
    u_vec   : phase-field, 1-D array of length Nx*Ny (row-major Nx×Ny)
    g       : gap field, shape (Nx, Ny)
    eps     : interface thickness ε
    lx, ly  : grid spacings in x and y
    sigma   : σ = −cos θ
    C_sigma : precomputed C(σ)
    """
    Nx, Ny = g.shape
    u = u_vec.reshape(Nx, Ny)

    pf = _PERIMETER_PREFACTOR
    inv_eps = 1.0 / eps
    area = 0.5 * lx * ly

    u_xp = _roll_xp(u)
    u_yp = _roll_yp(u)
    u_xpyp = _roll_xpyp(u)
    g_xp = _roll_xp(g)
    g_yp = _roll_yp(g)
    g_xpyp = _roll_xpyp(g)

    # Triangle 0
    u_q0 = (u + u_xp + u_yp) / 3.0
    g_q0 = (g + g_xp + g_yp) / 3.0
    gx_q0 = (u_xp - u) / lx
    gy_q0 = (u_yp - u) / ly
    e0 = g_q0 * C_sigma * pf * (eps * (gx_q0**2 + gy_q0**2) + _W(u_q0) * inv_eps) + 2.0 * sigma * u_q0

    # Triangle 1
    u_q1 = (u_xpyp + u_xp + u_yp) / 3.0
    g_q1 = (g_xpyp + g_xp + g_yp) / 3.0
    gx_q1 = (u_xpyp - u_yp) / lx
    gy_q1 = (u_xpyp - u_xp) / ly
    e1 = g_q1 * C_sigma * pf * (eps * (gx_q1**2 + gy_q1**2) + _W(u_q1) * inv_eps) + 2.0 * sigma * u_q1

    return float(area * np.sum(e0 + e1))


def phase_field_gradient(
    u_vec: np.ndarray,
    g: np.ndarray,
    eps: float,
    lx: float,
    ly: float,
    sigma: float,
    C_sigma: float,
) -> np.ndarray:
    """
    Exact analytic gradient of phase_field_energy w.r.t. u_vec.

    Returns a 1-D array of the same length as u_vec.
    """
    Nx, Ny = g.shape
    u = u_vec.reshape(Nx, Ny)

    pf = _PERIMETER_PREFACTOR
    inv_eps = 1.0 / eps
    area = 0.5 * lx * ly

    u_xp = _roll_xp(u)
    u_yp = _roll_yp(u)
    u_xpyp = _roll_xpyp(u)
    g_xp = _roll_xp(g)
    g_yp = _roll_yp(g)
    g_xpyp = _roll_xpyp(g)

    # ------------------------------------------------------------------
    # Triangle 0: vertices (i,j), (i+1,j), (i,j+1)
    # ------------------------------------------------------------------
    u_q0 = (u + u_xp + u_yp) / 3.0
    g_q0 = (g + g_xp + g_yp) / 3.0
    gx_q0 = (u_xp - u) / lx
    gy_q0 = (u_yp - u) / ly

    de_du0 = g_q0 * C_sigma * pf * inv_eps * _dW(u_q0) + 2.0 * sigma
    de_dgx0 = g_q0 * C_sigma * pf * eps * 2.0 * gx_q0
    de_dgy0 = g_q0 * C_sigma * pf * eps * 2.0 * gy_q0

    # Potential term: v0 added to (i,j), (i+1,j), (i,j+1)
    v0 = (area / 3.0) * de_du0
    # Gradient x-term: s0x subtracted from (i,j), added to (i+1,j)
    s0x = (area / lx) * de_dgx0
    # Gradient y-term: s0y subtracted from (i,j), added to (i,j+1)
    s0y = (area / ly) * de_dgy0

    G = v0 + np.roll(v0, 1, axis=0) + np.roll(v0, 1, axis=1)
    G += -s0x + np.roll(s0x, 1, axis=0)
    G += -s0y + np.roll(s0y, 1, axis=1)

    # ------------------------------------------------------------------
    # Triangle 1: vertices (i+1,j+1), (i+1,j), (i,j+1)
    # ------------------------------------------------------------------
    u_q1 = (u_xpyp + u_xp + u_yp) / 3.0
    g_q1 = (g_xpyp + g_xp + g_yp) / 3.0
    gx_q1 = (u_xpyp - u_yp) / lx
    gy_q1 = (u_xpyp - u_xp) / ly

    de_du1 = g_q1 * C_sigma * pf * inv_eps * _dW(u_q1) + 2.0 * sigma
    de_dgx1 = g_q1 * C_sigma * pf * eps * 2.0 * gx_q1
    de_dgy1 = g_q1 * C_sigma * pf * eps * 2.0 * gy_q1

    # Potential term: v1 added to (i+1,j+1), (i+1,j), (i,j+1)
    v1 = (area / 3.0) * de_du1
    # Gradient x-term: s1x subtracted from (i,j+1), added to (i+1,j+1)
    s1x = (area / lx) * de_dgx1
    # Gradient y-term: s1y subtracted from (i+1,j), added to (i+1,j+1)
    s1y = (area / ly) * de_dgy1

    G += np.roll(v1, 1, axis=0) + np.roll(v1, 1, axis=1) + np.roll(np.roll(v1, 1, axis=0), 1, axis=1)
    G += -np.roll(s1x, 1, axis=1) + np.roll(np.roll(s1x, 1, axis=0), 1, axis=1)
    G += -np.roll(s1y, 1, axis=0) + np.roll(np.roll(s1y, 1, axis=0), 1, axis=1)

    return G.ravel()


def compute_volume(u_vec: np.ndarray, g: np.ndarray, lx: float, ly: float) -> float:
    """
    Volume functional V[u] = ∫_ω u(x)·g(x) dx via P1 FEM centroid quadrature.
    """
    Nx, Ny = g.shape
    u = u_vec.reshape(Nx, Ny)

    area = 0.5 * lx * ly

    u_xp = _roll_xp(u)
    u_yp = _roll_yp(u)
    u_xpyp = _roll_xpyp(u)
    g_xp = _roll_xp(g)
    g_yp = _roll_yp(g)
    g_xpyp = _roll_xpyp(g)

    u_q0 = (u + u_xp + u_yp) / 3.0
    g_q0 = (g + g_xp + g_yp) / 3.0
    u_q1 = (u_xpyp + u_xp + u_yp) / 3.0
    g_q1 = (g_xpyp + g_xp + g_yp) / 3.0

    return float(area * np.sum(u_q0 * g_q0 + u_q1 * g_q1))


def compute_volume_gradient(g: np.ndarray, lx: float, ly: float) -> np.ndarray:
    """
    Gradient of compute_volume w.r.t. u_vec. Returns a 1-D array of length Nx*Ny.

    Each node receives (area_T/3)·g_q contributions from the 6 incident triangles,
    giving a locally smoothed version of g. For uniform g this collapses to g·lx·ly.
    """
    Nx, Ny = g.shape
    aw3 = (lx * ly) / 6.0  # triangle area / 3

    g_xp = _roll_xp(g)
    g_yp = _roll_yp(g)
    g_xpyp = _roll_xpyp(g)

    g_q0 = (g + g_xp + g_yp) / 3.0
    g_q1 = (g_xpyp + g_xp + g_yp) / 3.0

    c0 = aw3 * g_q0
    c1 = aw3 * g_q1

    # Triangle 0 contributes c0 to (i,j), (i+1,j), (i,j+1)
    vg = c0 + np.roll(c0, 1, axis=0) + np.roll(c0, 1, axis=1)
    # Triangle 1 contributes c1 to (i+1,j+1), (i+1,j), (i,j+1)
    vg += np.roll(np.roll(c1, 1, axis=0), 1, axis=1) + np.roll(c1, 1, axis=0) + np.roll(c1, 1, axis=1)

    return vg.ravel()


def droplet_initial(
    Nx: int, Ny: int, l: float, eps: float, vol_frac: float
) -> np.ndarray:
    """
    Smart initial condition: circular droplet, stripe, or inverted droplet.

    Selects the shape with the smallest perimeter for the given vol_frac:
    - vol_frac < 1/π  ≈ 0.318: circular droplet (circle beats stripe)
    - 1/π ≤ vol_frac ≤ 1−1/π: horizontal stripe spanning the domain
    - vol_frac > 1−1/π ≈ 0.682: circular void in a liquid background

    Returns a 1-D array of length Nx*Ny.
    """
    Lx = Nx * l
    Ly = Ny * l

    droplet_threshold = 1.0 / np.pi   # ≈ 0.318

    if vol_frac <= droplet_threshold:
        r = np.sqrt(vol_frac * Lx * Ly / np.pi)
        xc, yc = 0.5 * Lx, 0.5 * Ly
        x = (np.arange(Nx) + 0.5) * l
        y = (np.arange(Ny) + 0.5) * l
        dist = np.sqrt((x[:, np.newaxis] - xc) ** 2 + (y[np.newaxis, :] - yc) ** 2)
        u = 0.5 * (1.0 - np.tanh((dist - r) / eps))
    elif vol_frac >= 1.0 - droplet_threshold:
        # Inverted droplet: circular void of radius r in liquid
        void_frac = 1.0 - vol_frac
        r = np.sqrt(void_frac * Lx * Ly / np.pi)
        xc, yc = 0.5 * Lx, 0.5 * Ly
        x = (np.arange(Nx) + 0.5) * l
        y = (np.arange(Ny) + 0.5) * l
        dist = np.sqrt((x[:, np.newaxis] - xc) ** 2 + (y[np.newaxis, :] - yc) ** 2)
        u = 0.5 * (1.0 + np.tanh((dist - r) / eps))
    else:
        # Horizontal stripe spanning the full y-extent
        width = vol_frac * Lx
        xc = 0.5 * Lx
        x = (np.arange(Nx) + 0.5) * l
        u_x = 0.5 * (np.tanh((x - (xc - width / 2)) / eps) - np.tanh((x - (xc + width / 2)) / eps))
        u = u_x[:, np.newaxis] * np.ones((1, Ny))

    return u.ravel()


def square_initial(
    Nx: int, Ny: int, l: float, eps: float, vol_fraction: float
) -> np.ndarray:
    """
    Smooth square-droplet initial condition on a periodic Nx×Ny grid.

    The square is centred with side length √(vol_fraction·Nx·Ny·l²) and edges
    smoothed by tanh with width eps. Returns a 1-D array of length Nx*Ny.
    """
    Lx = Nx * l
    Ly = Ny * l
    a = np.sqrt(vol_fraction * Lx * Ly)
    xc = 0.5 * Lx
    yc = 0.5 * Ly

    x = (np.arange(Nx) + 0.5) * l  # (Nx,)
    y = (np.arange(Ny) + 0.5) * l  # (Ny,)
    x = x[:, np.newaxis]  # (Nx, 1)
    y = y[np.newaxis, :]  # (1, Ny)

    ux = 0.5 * (np.tanh((x - (xc - a / 2)) / eps) - np.tanh((x - (xc + a / 2)) / eps))
    uy = 0.5 * (np.tanh((y - (yc - a / 2)) / eps) - np.tanh((y - (yc + a / 2)) / eps))

    return (ux * uy).ravel()


def solve_volume_constrained(
    energy_fn,
    gradient_fn,
    vol_grad: np.ndarray,
    u0: np.ndarray,
    vol_target: float,
    contact: np.ndarray = None,
    g_tol: float = 1e-5,
    max_iter: int = 500,
    lbfgs_memory: int = 10,
    verbose: bool = False,
):
    """
    Minimise energy_fn(u) subject to ⟨vol_grad, u⟩ = vol_target and 0 ≤ u ≤ 1.

    Uses NuMPI's projected L-BFGS solver. The volume constraint is linear in u,
    so the Lagrange multiplier is available in closed form at every iterate.

    Parameters
    ----------
    energy_fn   : callable u_vec → float
    gradient_fn : callable u_vec → ndarray (same shape as u_vec)
    vol_grad    : gradient of the volume functional, 1-D array
    u0          : initial phase-field, 1-D array
    vol_target  : target volume V*
    contact     : optional bool array marking nodes forced to u=0
    g_tol       : convergence tolerance on the ∞-norm of the KKT residual
    max_iter    : maximum iterations
    lbfgs_memory: number of (s,y) pairs retained
    verbose     : print per-iteration diagnostics

    Returns
    -------
    (u, lambda, residual) — optimal phase-field, Laplace-pressure multiplier,
                            final KKT ∞-norm
    """

    def fun_and_grad(x):
        return energy_fn(x), gradient_fn(x)

    constraint = LinearConstraint(vol_grad.ravel(), vol_target)

    zero_mask = contact.ravel() if contact is not None else None

    result = l_bfgs_projected(
        fun_and_grad,
        u0.ravel(),
        constraint,
        bounds_lo=0.0,
        bounds_hi=1.0,
        zero_mask=zero_mask,
        gtol=g_tol,
        maxiter=max_iter,
        maxcor=lbfgs_memory,
        disp=verbose,
    )

    return result.x, result.multiplier, result.max_grad
