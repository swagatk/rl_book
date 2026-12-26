"""
On which side of the obstacle do the plans pass, and which plans touch it?
Trains four policies on the obstacle task exactly as run_experiments.py
does, and computes one plan (Diffusion Policy: 20 plans) for each of many
start positions. Saves results/sides.json.

Usage (from this folder):  python sides.py --jobs 4
"""
import argparse
import json
import multiprocessing as mp
import os
import pathlib

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
POLICIES = ["squared error", "absolute error", "ACT", "Diffusion"]
STARTS = np.linspace(-0.2, 0.2, 41)     # the starts of the task
N_SAMPLES = 20


def path(plan, start):
  """The positions (x, y) at the start and after each planned action."""
  from obstacle import STEP
  moves = STEP * np.clip(plan, -1, 1)
  return np.vstack([start, start + np.cumsum(moves, axis=0)])


def crossing(positions):
  """x where the path is level with the centre of the obstacle (y = 0)."""
  x, y = np.asarray(positions).T
  above = np.flatnonzero(y >= 0)
  if not len(above):
    return None
  i = above[0]
  return float(x[i - 1] + (x[i] - x[i - 1]) * -y[i - 1] / (y[i] - y[i - 1]))


def touches(positions):
  from obstacle import RADIUS
  return bool((np.linalg.norm(positions, axis=1) < RADIUS).any())


def one_run(job):
  policy, seed = job
  import tensorflow as tf
  tf.config.threading.set_intra_op_parallelism_threads(1)
  tf.config.threading.set_inter_op_parallelism_threads(1)
  from settings import BATCH, N_DEMOS, N_UPDATES, POLICIES as KINDS
  from obstacle import Obstacle, ObstacleExpert
  from run_experiments import make_agent, predictions
  from experts import collect
  from sac_utils import provenance, seed_everything
  seed_everything(seed)
  env = Obstacle()
  demos = collect(env, ObstacleExpert(), N_DEMOS, seed)
  agent = make_agent(KINDS[policy][0], env, KINDS[policy][1], BATCH, seed)
  agent.set_data(demos)
  losses = agent.fit(N_UPDATES).reshape(N_UPDATES, -1)[:, 0]
  x, hit = [], []
  for start in STARTS:
    state = np.array([start, -1.0, 0.0])
    plans = predictions(agent, state, N_SAMPLES)
    # Diffusion Policy: all samples; the others: the plan without chance
    plans = plans if policy == "Diffusion" else plans[:1]
    paths = [path(p, state[:2]) for p in plans]
    x.append([crossing(p) for p in paths])
    hit.append([touches(p) for p in paths])
  print(f"{policy:15s} seed {seed}: {np.mean(hit):.0%} of the plans touch"
        " the obstacle", flush=True)
  return dict(policy=policy, seed=seed, crossing=x, touches=hit,
              final_loss=float(losses[-400:].mean()),
              demos=[[float(s[0, 0]), crossing(s[:, :2])]
                     for s, _ in demos],
              provenance=dict(provenance(), threads=1))


def main():
  from settings import SEEDS
  parser = argparse.ArgumentParser()
  parser.add_argument("--jobs", type=int, default=os.cpu_count())
  parser.add_argument("--seeds", type=int, default=SEEDS)
  parser.add_argument("--out", type=pathlib.Path,
                      default=HERE / "results" / "sides.json")
  args = parser.parse_args()
  jobs = [(p, s) for p in reversed(POLICIES) for s in range(args.seeds)]
  with mp.get_context("spawn").Pool(min(args.jobs, len(jobs)),
                                    maxtasksperchild=1) as pool:
    runs = pool.map(one_run, jobs, chunksize=1)
  args.out.parent.mkdir(parents=True, exist_ok=True)
  args.out.write_text(json.dumps(dict(starts=STARTS.tolist(), runs=runs)))
  print("Saved", args.out)


if __name__ == "__main__":
  main()
