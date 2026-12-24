"""
Where does the gripper go if the agent cannot see the goal? Train three
agents without the goal and record the final position in the 100
evaluation episodes. The result goes to results/fetch_goal_hidden.json.
"""
import json
import multiprocessing as mp
import pathlib

import numpy as np

OUT = pathlib.Path(__file__).resolve().parent / "results"


def one_agent(seed):
  import tensorflow as tf
  tf.config.threading.set_intra_op_parallelism_threads(1)
  tf.config.threading.set_inter_op_parallelism_threads(1)
  from sac import SACAgent, train_sac
  from sac_utils import make_env, provenance, seed_everything
  seed_everything(seed)
  env = make_env("FetchReachDense-v4", hide_goal=True)
  agent = SACAgent(10, 4, seed=seed)
  train_sac(env, agent, 20_000, seed)
  goals, final = [], []
  for i in range(100):
    state, _ = env.reset(seed=10_000 + i)
    goals.append(env.unwrapped.goal.tolist())
    for _ in range(50):
      state = env.step(agent.greedy(state))[0]
    final.append(state[:3].tolist())          # position of the gripper
  return dict(seed=seed, goals=goals, final=final, provenance=provenance())


if __name__ == "__main__":
  with mp.get_context("spawn").Pool(3) as pool:
    runs = pool.map(one_agent, range(3))
  for r in runs:
    goals, final = np.array(r["goals"]), np.array(r["final"])
    centre = goals.mean(axis=0)
    print(f"seed {r['seed']}: spread of the final positions "
          f"{100 * final.std(axis=0).max():.2f} cm, distance of their mean "
          f"from the mean goal "
          f"{100 * np.linalg.norm(final.mean(axis=0) - centre):.1f} cm")
  best = -50 * np.linalg.norm(goals - centre, axis=1).mean()
  print(f"return for staying at the mean goal all the time: {best:.2f}")
  OUT.mkdir(exist_ok=True)
  (OUT / "fetch_goal_hidden.json").write_text(json.dumps(runs))
