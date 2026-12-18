"""
Estimate pi by Monte Carlo sampling (Listing est_pi_code) and save the
two panels of the figure. Usage:  python estimate_pi.py
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

rng = np.random.default_rng(0)
n_max = 10_000
points = rng.uniform(0.0, 1.0, size=(n_max, 2))   # x, y in the square
inside = np.sum(points**2, axis=1) <= 1.0        # x^2 + y^2 <= r^2
n = np.arange(1, n_max + 1)
pi_estimate = 4 * np.cumsum(inside) / n          # estimate after n points
for k in [10, 100, 1000, 10_000]:
  print(f"n = {k:>6}: pi is about {pi_estimate[k - 1]:.4f}")

plt.figure(figsize=(4, 4))
plt.scatter(*points[inside].T, s=1, label="inside the circle")
plt.scatter(*points[~inside].T, s=1, label="outside the circle")
theta = np.linspace(0, np.pi / 2, 200)
plt.plot(np.cos(theta), np.sin(theta), c="black")
plt.xlabel("x")
plt.ylabel("y")
plt.savefig("../latex/figures/chap03/estim_pi_circ.png", dpi=150, bbox_inches="tight")

plt.figure(figsize=(5, 3.5))
plt.semilogx(n, pi_estimate, label="estimate")
plt.axhline(np.pi, c="r", label=r"$\pi$")
plt.xlabel("Number of samples (n)")
plt.ylabel(r"Estimate of $\pi$")
plt.grid(color="gray", alpha=0.3)
plt.legend(loc="best")
plt.savefig("../latex/figures/chap03/pi_estimate.png", dpi=150, bbox_inches="tight")
