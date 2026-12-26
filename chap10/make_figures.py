"""
Draw the figures of Chapter 10 from results/act_results.json, the diagram
of the model, and pictures of the robot task (these need a computer that
can render MuJoCo; without one, they are skipped).

Usage (from this folder):  python make_figures.py
"""
import json
import os
import pathlib

os.environ.setdefault("MUJOCO_GL", "egl")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from make_table import TITLES, rows_of, select

HERE = pathlib.Path(__file__).resolve().parent
FIGURES = HERE.parent / "latex" / "figures" / "chap10"


def chunk_figure(runs):
  """Success rate against the chunk size, whole chunks."""
  tasks = [t for t in TITLES
           if len({k for _, k in rows_of(runs, t)}) > 1]
  fig, axes = plt.subplots(1, len(tasks), figsize=(3.1 * len(tasks), 2.9),
                           sharey=True, squeeze=False)
  for ax, task in zip(axes[0], tasks):
    for policy, colour in [("ACT", "tab:blue"),
                           ("without CVAE", "tab:orange")]:
      ks = [k for p, k in rows_of(runs, task) if p == policy]
      y = [[r["results"]["whole chunk"]["success_rate"]
            for r in select(runs, task, policy, k)] for k in ks]
      ax.plot(ks, [np.mean(v) for v in y], "o-", c=colour, ms=4,
              label=policy)
      ax.fill_between(ks, [min(v) for v in y], [max(v) for v in y],
                      color=colour, alpha=0.2, lw=0)
    ax.set_title(TITLES[task].replace(", ", ",\n"), fontsize=9)
    ax.set_xlabel("Chunk size $k$")
    ax.set_xticks(ks)
    ax.set_ylim(-0.03, 1.03)
    ax.grid(alpha=0.3)
  axes[0, 0].set_ylabel("Success rate")
  axes[0, 0].legend(frameon=False, fontsize=8)
  return fig


def latent_figure(runs):
  """What the policies plan at the moment when an expert may hesitate."""
  fig, axes = plt.subplots(1, 2, figsize=(6.5, 2.9), sharey=True)
  for ax, policy in zip(axes, ["without CVAE", "ACT"]):
    p = select(runs, "hesitant", policy, 20)[0]["probe"]
    steps = np.arange(1, len(p["zero"]) + 1)
    if policy == "ACT":
      for i, y in enumerate(p["random"]):
        ax.plot(steps, y, c="tab:blue", alpha=0.3, lw=0.8,
                label=None if i else "$z$ at random")
    ax.plot(steps, p["zero"], c="black", lw=2,
            label="$z=0$" if policy == "ACT" else "prediction")
    ax.set_title("ACT" if policy == "ACT" else "Without CVAE", fontsize=10)
    ax.set_xlabel("Planned step")
    ax.grid(alpha=0.3)
    ax.set_ylim(-1.35, 0.06)       # room for the legend
    ax.legend(frameon=False, fontsize=8, loc="lower left")
  axes[0].set_ylabel("Vertical action")
  return fig


def model_figure():
  """The two halves of ACT during training."""
  fig, ax = plt.subplots(figsize=(7, 3.0))
  ax.set_xlim(0, 14)
  ax.set_ylim(0, 6)
  ax.axis("off")

  def box(x, y, w, h, text, colour):
    ax.add_patch(plt.Rectangle((x, y), w, h, fc=colour, ec="black", lw=0.8))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=9)

  def arrow(a, b):
    ax.annotate("", b, a, arrowprops=dict(arrowstyle="-|>", lw=0.9,
                                          color="black"))
  grey, blue, orange = "#eeeeee", "#cfe2f3", "#fce5cd"
  box(0.1, 0.4, 1.5, 0.9, "[CLS]", grey)
  box(1.8, 0.4, 1.0, 0.9, "$s_t$", grey)
  box(3.0, 0.4, 2.5, 0.9, "$a_t \\ldots a_{t+k-1}$", grey)
  box(0.1, 2.3, 5.4, 1.2, "encoder\n(only for training)", orange)
  for x in (0.85, 2.3, 4.25):
    arrow((x, 1.3), (x, 2.3))
  box(0.1, 4.5, 2.4, 0.9, "$\\mu, \\sigma$", orange)
  arrow((0.85, 3.5), (0.85, 4.5))
  box(4.0, 4.5, 3.0, 0.9, "$z=\\mu+\\sigma\\epsilon$", orange)
  arrow((2.5, 4.95), (4.0, 4.95))
  box(7.2, 0.4, 1.0, 0.9, "$s_t$", grey)
  box(8.6, 0.4, 5.0, 0.9, "$k$ learned queries", blue)
  box(8.6, 2.3, 5.0, 1.2, "decoder (the policy)", blue)
  arrow((11.1, 1.3), (11.1, 2.3))
  arrow((7.7, 1.3), (8.6, 2.6))
  arrow((7.0, 4.7), (8.6, 3.2))
  box(8.6, 4.5, 5.0, 0.9, "$\\hat{a}_t \\ldots \\hat{a}_{t+k-1}$", grey)
  arrow((11.1, 3.5), (11.1, 4.5))
  return fig


def task_figure():
  """Four moments of a demonstration of the robot task."""
  import gymnasium as gym
  import gymnasium_robotics
  from experts import PickExpert
  gym.register_envs(gymnasium_robotics)
  env = gym.make("FetchPickAndPlace-v4", max_episode_steps=100,
                 render_mode="rgb_array", width=480, height=400)
  expert, (o, _) = PickExpert(), env.reset(seed=1)
  expert.reset(None)
  frames, phases = [], []
  for _ in range(45):
    frames.append(env.render())
    a = expert.act(np.append(o["observation"], o["desired_goal"]))
    phases.append(expert.phase)
    o = env.step(np.float32(a))[0]
  env.close()
  shown = [0, phases.index(1), phases.index(2) + 3, 44]
  fig, axes = plt.subplots(1, 4, figsize=(8, 1.8))
  for ax, i, text in zip(axes, shown, ["start", "above the cube", "grasp",
                                       "at the goal"]):
    ax.imshow(frames[i])
    ax.set_title(text, fontsize=9)
    ax.axis("off")
  return fig


def main():
  runs = json.loads((HERE / "results" / "act_results.json").read_text())["runs"]
  figures = {"act_model.png": model_figure,
             "chunk_size.png": lambda: chunk_figure(runs),
             "latent.png": lambda: latent_figure(runs),
             "pick_task.png": task_figure}
  if not all(select(runs, "hesitant", p, 20) for p in ("ACT", "without CVAE")):
    figures.pop("latent.png")
  for name, draw in figures.items():
    try:
      fig = draw()
    except Exception as e:
      if name != "pick_task.png":
        raise
      print("Skipped", name, "because rendering failed:", e)
      continue
    fig.savefig(FIGURES / name, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("Wrote", FIGURES / name)


if __name__ == "__main__":
  main()
