"""Training curves for the figures of Chapters 5 and 6."""
import numpy as np

COLOURS = ["tab:blue", "tab:orange", "tab:green", "tab:red"]


def smooth(end_steps, returns, grid, window):
  """Mean return of the last `window` episodes at each step of grid (NaN
  until the first `window` episodes have ended)."""
  end_steps, returns = np.asarray(end_steps), np.asarray(returns, float)
  c = np.insert(np.cumsum(returns), 0, 0.0)
  n = np.searchsorted(end_steps, grid, side="right")
  out = np.full(len(grid), np.nan)
  ok = n >= window
  out[ok] = (c[n[ok]] - c[n[ok] - window]) / window
  return out


def plot_curves(ax, groups, window):
  """groups: list of (label, runs); a line for the mean over the seeds and
  a band from the lowest to the highest seed. Each method is drawn up to
  its own number of training steps."""
  for colour, (label, runs) in zip(COLOURS, groups):
    grid = np.linspace(0, runs[0]["steps"], 201)
    y = np.array([smooth(r["end_steps"], r["train_returns"], grid, window)
                  for r in runs])
    ok = ~np.isnan(y).any(axis=0)        # where every seed has a value
    x = grid[ok] / 1000
    ax.plot(x, y[:, ok].mean(axis=0), c=colour, label=label)
    ax.fill_between(x, y[:, ok].min(axis=0), y[:, ok].max(axis=0),
                    color=colour, alpha=0.2, lw=0)
  ax.set_xlabel("Environment steps (thousands)")
  ax.set_ylabel(f"Return (mean of last {window} episodes)")
  ax.grid(alpha=0.3)
  ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2,
            frameon=False)
