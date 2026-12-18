"""
Plot a Blackjack value function as two surfaces and a policy as two
grids (with and without a usable ace), for player sums 12 to 21.
States below 12 are left out: there, hitting can never bust.
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

SUMS = np.arange(12, 22)
DEALER = np.arange(1, 11)


def plot_blackjack_values(V, filename, zlabel="State value"):
  fig = plt.figure(figsize=(12, 5))
  for i, usable_ace in enumerate([1, 0]):
    ax = fig.add_subplot(1, 2, i + 1, projection="3d")
    X, Y = np.meshgrid(SUMS, DEALER)
    Z = np.array([[V.get((x, y, usable_ace), np.nan) for x in SUMS]
                  for y in DEALER])
    ax.plot_surface(X, Y, Z, rstride=1, cstride=1, cmap=plt.cm.coolwarm,
                    vmin=-1.0, vmax=1.0)
    ax.set_title("Usable ace" if usable_ace else "No usable ace")
    ax.set_xlabel("Player's sum")
    ax.set_ylabel("Dealer's showing card")
    ax.set_zlabel(zlabel)
    ax.set_zlim(-1, 1)
    ax.view_init(ax.elev, -120)
  fig.savefig(filename, dpi=150, bbox_inches="tight")
  plt.close(fig)


def plot_blackjack_policy(policies, titles, filename):
  """policies: list of dicts state -> action (0 stick, 1 hit);
  one row of two grids (usable ace, no usable ace) per policy."""
  cmap = matplotlib.colors.ListedColormap(["#c6dbef", "#fdae6b"])
  fig, axes = plt.subplots(len(policies), 2,
                           figsize=(10, 4.2 * len(policies)),
                           squeeze=False)
  for row, (policy, title) in enumerate(zip(policies, titles)):
    for col, usable_ace in enumerate([1, 0]):
      ax = axes[row, col]
      Z = np.array([[policy.get((x, y, usable_ace), -1) for x in SUMS]
                    for y in DEALER], dtype=float)
      Z = np.ma.masked_less(Z, 0)                # unvisited states: blank
      ax.imshow(Z, cmap=cmap, vmin=0, vmax=1, origin="lower",
                extent=[11.5, 21.5, 0.5, 10.5])
      for y in DEALER:
        for x in SUMS:
          a = policy.get((x, y, usable_ace))
          if a is not None:
            ax.text(x, y, "H" if a else "S", ha="center", va="center",
                    fontsize=8)
      ax.set_xticks(SUMS)
      ax.set_yticks(DEALER)
      ax.set_xlabel("Player's sum")
      ax.set_ylabel("Dealer's showing card")
      ace = "usable ace" if usable_ace else "no usable ace"
      ax.set_title(f"{title}, {ace}")
  fig.tight_layout()
  fig.savefig(filename, dpi=150, bbox_inches="tight")
  plt.close(fig)
