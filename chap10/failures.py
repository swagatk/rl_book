"""
Where do the policies for the robot arm get stuck? Trains some of them
again (seed 0), some also for longer, and sorts 100 evaluation episodes
by what happened at the end. Saves results/failures.json.

Usage (from this folder):  python failures.py
"""
import argparse
import collections
import json
import multiprocessing as mp
import os
import pathlib
import sys

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
# name, pauses, chunk size, CVAE, updates, executed actions of a chunk
CASES = [("scripted, k=1", False, 1, False, 5000, None),
         ("scripted, k=1, longer training", False, 1, False, 20_000, None),
         ("scripted, k=20, first action", False, 20, False, 5000, 1),
         ("hesitant, k=1", True, 1, False, 5000, None),
         ("hesitant, k=1, longer training", True, 1, False, 20_000, None),
         ("hesitant, k=20", True, 20, False, 5000, None),
         ("hesitant, k=20, longer training", True, 20, False, 20_000, None),
         ("hesitant, k=20, ACT, first action", True, 20, True, 5000, 1)]


def outcome(states, solved):
  """What happened in the last 20 steps of an episode."""
  hand, cube, width = states[:, :3], states[:, 3:6], states[:, 9:11].sum(1)
  moved = np.linalg.norm(cube[-1] - cube[0]) > 0.03
  if solved:
    return "solved"
  if np.linalg.norm(hand - cube, axis=1)[-20:].max() < 0.02 and not moved:
    return ("closed, not lifted" if width[-20:].mean() < 0.06
            else "at the cube, open")
  if not moved and np.linalg.norm((hand - cube)[-20:, :2], axis=1).max() < 0.03:
    return "waits above the cube"
  return "cube moved, not at the goal" if moved else "other"


def one_case(case):
  import tensorflow as tf
  tf.config.threading.set_intra_op_parallelism_threads(1)
  tf.config.threading.set_inter_op_parallelism_threads(1)
  from act import ACTAgent, Runner
  from experts import PickExpert, collect, make_env, run_episode
  from sac_utils import provenance, seed_everything
  name, pauses, chunk, cvae, updates, n_execute = case
  seed_everything(0)
  env = make_env("FetchPickAndPlace-v4")
  agent = ACTAgent(28, 4, chunk, cvae=cvae)
  agent.set_data(collect(env, PickExpert(pauses), 50))
  agent.fit(updates)
  runner, counts = Runner(agent, n_execute), collections.Counter()
  for i in range(100):
    runner.reset()
    states, _, _, solved = run_episode(env, runner.act, 100_000 + i)
    counts[outcome(states, solved)] += 1
  print(name, dict(counts), flush=True)
  return dict(name=name, pauses=pauses, chunk=chunk, cvae=cvae,
              n_updates=updates, n_execute=n_execute, counts=counts,
              provenance=dict(provenance(), threads=1))


if __name__ == "__main__":
  sys.path.append(str(HERE.parent / "chap08"))
  parser = argparse.ArgumentParser()
  parser.add_argument("--jobs", type=int, default=os.cpu_count())
  parser.add_argument("--out", type=pathlib.Path,
                      default=HERE / "results" / "failures.json")
  args = parser.parse_args()
  with mp.get_context("spawn").Pool(min(args.jobs, len(CASES)),
                                    maxtasksperchild=1) as pool:
    cases = pool.map(one_case, CASES, chunksize=1)
  args.out.write_text(json.dumps(dict(cases=cases), indent=1))
  print("Saved", args.out)
