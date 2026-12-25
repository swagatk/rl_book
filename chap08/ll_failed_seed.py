"""
What does the Lunar Lander agent that fails do? Train it again (SAC,
seed 1), check that it gets the same evaluation returns as in
results/sac_results.json, and record the state at every step of the 100
evaluation episodes. A summary of each episode goes to
results/ll_failed_seed.json. Takes about 35 minutes.
"""
import json
import pathlib

import numpy as np

RESULTS = pathlib.Path(__file__).resolve().parent / "results"
SEED = 1


def episode(env, agent, seed):
  state, _ = env.reset(seed=seed)
  states, score, end = [], 0.0, False
  while not end:
    state, reward, terminated, truncated, _ = env.step(agent.greedy(state))
    states.append(state)
    score += float(reward)
    end = terminated or truncated
  s = np.array(states)          # s[:, 1]: height, s[:, 6:]: leg contacts
  legs = s[:, 6:] > 0.5
  return dict(seed=seed, score=score, steps=len(s),
              terminated=bool(terminated),
              share_no_leg=float(np.mean(~legs.any(axis=1))),
              share_both_legs=float(np.mean(legs.all(axis=1))),
              median_height=float(np.median(s[:, 1])),
              x_y=[[round(float(v), 3) for v in row]
                   for row in s[::25, :2]],     # every 25th step
              last_state=[round(float(v), 4) for v in s[-1]])


if __name__ == "__main__":
  import tensorflow as tf
  # one thread, as in run_experiments.py
  tf.config.threading.set_intra_op_parallelism_threads(1)
  tf.config.threading.set_inter_op_parallelism_threads(1)
  from sac import SACAgent, train_sac
  from sac_utils import make_env, provenance, seed_everything
  from settings import SETTINGS
  seed_everything(SEED)
  env = make_env("LunarLander-v3", continuous=True)
  agent = SACAgent(8, 2, seed=SEED, **SETTINGS["LunarLander-v3"])
  train_sac(env, agent, 200_000, SEED)
  episodes = [episode(env, agent, 10_000 + i) for i in range(100)]
  saved = next(r for r in json.loads(
      (RESULTS / "sac_results.json").read_text())["runs"]
      if (r["experiment"], r["method"], r["seed"]) ==
      ("lunarlander", "SAC", SEED))
  same = bool(np.allclose(saved["returns"], [e["score"] for e in episodes]))
  (RESULTS / "ll_failed_seed.json").write_text(json.dumps(dict(
      episodes=episodes, same_returns_as_in_the_table=same,
      provenance=provenance())))
  print("same returns as in the table:", same)
  for key in ["score", "steps", "terminated", "share_no_leg",
              "share_both_legs", "median_height"]:
    values = [e[key] for e in episodes]
    print(f"{key:16s} mean {np.mean(values):7.3f}, median "
          f"{np.median(values):7.3f}, min {np.min(values):7.3f}, "
          f"max {np.max(values):7.3f}")
