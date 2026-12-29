"""Chapter 7: a complete interior point method in a few lines."""

from __future__ import annotations

import numpy as np
from bookutils import record

from pyjmpc.solvers import create_solver


# snippet: ipm
def interior_point(H, f, M, b, tolerance=1e-8, max_iterations=50):
    """Solve min z'Hz/2 + f'z subject to Mz <= b with Wright's choice of sigma."""
    z, lam, t = np.zeros(f.size), np.ones(b.size), np.ones(b.size)
    mu, sigma = lam @ t / b.size, 0.1
    for iteration in range(1, max_iterations + 1):
        r_dual = -(H @ z + f + M.T @ lam)
        r_primal = b - M @ z
        centring = sigma * mu / lam
        weight = lam / t
        matrix = H + M.T @ (weight[:, None] * M)
        dz = np.linalg.solve(matrix, r_dual + M.T @ (weight * (r_primal - centring)))
        dlam = weight * (M @ dz - r_primal + centring)
        dt = -t + centring - dlam / weight
        value, change = np.r_[lam, t], np.r_[dlam, dt]
        falling = change < 0
        alpha = min(1.0, 0.9995 * np.min(-value[falling] / change[falling], initial=np.inf))
        z, lam, t = z + alpha * dz, lam + alpha * dlam, t + alpha * dt
        mu, old = lam @ t / b.size, mu
        sigma = min((mu / old) ** 3, 0.99999)
        residual = max(np.abs(H @ z + f + M.T @ lam).max(), np.abs(M @ z + t - b).max())
        if mu < tolerance and residual < tolerance:
            break
    return z, lam, iteration
# snippet: end


rng = np.random.default_rng(1)
errors, counts, alarms = [], [], 0
for _ in range(200):
    n, m = rng.integers(2, 12), rng.integers(4, 60)
    root = rng.standard_normal((n, n))
    H, f = root @ root.T + 0.1 * np.eye(n), rng.standard_normal(n)
    M, b = rng.standard_normal((m, n)), rng.uniform(0.1, 1, m)
    z, _, iterations = interior_point(H, f, M, b)
    reference = create_solver("wright", tolerance=1e-11, max_iterations=200).solve(H, f, M, b)
    mehrotra = create_solver("mehrotra", tolerance=1e-8, max_iterations=200).solve(H, f, M, b)
    alarms += mehrotra.status == -4
    assert reference.success
    errors.append(np.abs(z - reference.x).max())
    counts.append(iterations)
record("ch07_newton", largest_difference=max(errors), median_iterations=np.median(counts),
       largest_iterations=max(counts),
       false_infeasible_alarms_of_mehrotra=int(alarms))
