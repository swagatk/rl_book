"""
Train SAC on FetchReachDense-v4 (seed 0) and save four pictures of one
evaluation episode for the book. Rendering without a screen needs EGL:
  MUJOCO_GL=egl python render_fetch.py
"""
import pathlib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sac import SACAgent, train_sac
from sac_utils import make_env, seed_everything

OUT = (pathlib.Path(__file__).resolve().parent.parent / "latex" / "figures"
       / "chap08" / "fetch_episode.png")
STEPS = [0, 3, 6, 49]           # the episode has 50 steps
EPISODE_SEED = 10_003           # an evaluation episode with a distant goal

if __name__ == "__main__":
  seed_everything(0)
  agent = SACAgent(16, 4)
  train_sac(make_env("FetchReachDense-v4"), agent, 20_000)
  env = make_env("FetchReachDense-v4", render_mode="rgb_array")
  state, _ = env.reset(seed=EPISODE_SEED)
  frames, distances = [], []
  for t in range(50):
    if t in STEPS:
      frames.append(env.render())
    state, reward, *_, info = env.step(agent.greedy(state))
    distances.append(-reward)
  print("distance to the goal after each step (cm):",
        [round(100 * float(d), 1) for d in distances])
  fig, axes = plt.subplots(1, 4, figsize=(6.5, 1.9))
  for ax, frame, t in zip(axes, frames, STEPS):
    ax.imshow(frame)
    ax.set_title(f"$t={t}$", fontsize=8)
    ax.axis("off")
  fig.tight_layout(pad=0.3)
  fig.savefig(OUT, dpi=250)
  print("Wrote", OUT)
