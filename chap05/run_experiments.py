"""
Run the Chapter 5 experiments. Every run (one method, one training seed)
is saved as soon as it finishes to runs/<experiment>_<method>_<seed>.json,
and runs that are already there are skipped, so an interrupted batch can
be continued. When all runs are done they are merged, with provenance,
into results/dqn_results.json. make_table.py and make_figures.py turn
that file into the tables and figures.

Usage (from this folder):
  python run_experiments.py --experiments cartpole mountaincar --jobs 2
  python run_experiments.py --experiments atari --jobs 1
"""
import argparse
import json
import multiprocessing as mp
import os
import pathlib
import time

HERE = pathlib.Path(__file__).resolve().parent
STEPS = {"cartpole": 50_000, "mountaincar": 50_000, "atari": 100_000}
METHODS = {"cartpole": ["DQN", "Double DQN"],
           "mountaincar": ["uniform", "PER", "shaping", "shaping+PER"],
           "atari": ["Double DQN", "random"]}
SEEDS = {"cartpole": 5, "mountaincar": 5, "atari": 3}
MC_SETTINGS = dict(lr=1e-3, train_every=4)
SHAPING_SCALE = 30.0
EVAL_EPISODES = {"cartpole": 100, "mountaincar": 100, "atari": 30}
EVAL_SEED = 10_000


def one_run(job):
  experiment, method, seed, steps, threads, out = job
  import numpy as np
  import tensorflow as tf
  if threads:     # one thread per run is best for the small networks
    tf.config.threading.set_intra_op_parallelism_threads(threads)
    tf.config.threading.set_inter_op_parallelism_threads(threads)
  import gymnasium as gym
  from dqn_utils import evaluate, provenance, seed_everything
  from dqn import DQNAgent, DQNPERAgent, dense_q_network, train
  seed_everything(seed)
  start = time.perf_counter()
  if experiment == "cartpole":
    env = eval_env = gym.make("CartPole-v1")
    agent = DQNAgent(dense_q_network((4,), 2),
                     double=method == "Double DQN", seed=seed)
  elif experiment == "mountaincar":
    from mountain_car import EnergyShaping
    env, eval_env = gym.make("MountainCar-v0"), gym.make("MountainCar-v0")
    if "shaping" in method:
      env = EnergyShaping(env, scale=SHAPING_SCALE)
    model = dense_q_network((2,), 3)
    if "PER" in method:
      agent = DQNPERAgent(model, b_steps=steps // MC_SETTINGS["train_every"],
                          seed=seed, **MC_SETTINGS)
    else:
      agent = DQNAgent(model, seed=seed, **MC_SETTINGS)
  else:
    from atari_dqn import SETTINGS, conv_q_network
    from wrappers import make_atari
    env, eval_env = make_atari(), make_atari(clip_reward=False)
    agent = DQNAgent(conv_q_network(env.action_space.n), seed=seed, **SETTINGS)
  if method == "random":
    end_steps, returns = [], []
    rng = np.random.default_rng(seed)
    policy = lambda state: int(rng.integers(env.action_space.n))
  else:
    end_steps, returns = train(env, agent, steps, seed=seed)
    policy = agent.greedy
  result = evaluate(eval_env, policy, EVAL_EPISODES[experiment], EVAL_SEED)
  result.update(experiment=experiment, method=method, seed=seed, steps=steps,
                end_steps=end_steps, train_returns=returns,
                seconds=round(time.perf_counter() - start, 1),
                provenance=provenance(threads=threads))
  tmp = out.with_suffix(".tmp")
  tmp.write_text(json.dumps(result))
  tmp.rename(out)
  print(f"{experiment:12s} {method:12s} seed {seed}: mean return "
        f"{result['mean_return']:.1f} ({result['seconds']:.0f} s)", flush=True)


def main():
  parser = argparse.ArgumentParser()
  parser.add_argument("--experiments", nargs="+", default=list(STEPS),
                      choices=list(STEPS))
  parser.add_argument("--seeds", type=int, default=None,
                      help="number of training seeds (default: as in the book)")
  parser.add_argument("--steps", type=int, default=None)
  parser.add_argument("--jobs", type=int, default=os.cpu_count())
  parser.add_argument("--threads", type=int, default=1,
                      help="TensorFlow threads per run; 0: let TensorFlow choose")
  parser.add_argument("--runs", type=pathlib.Path, default=HERE / "runs")
  parser.add_argument("--out", type=pathlib.Path,
                      default=HERE / "results" / "dqn_results.json")
  args = parser.parse_args()
  args.runs.mkdir(parents=True, exist_ok=True)
  jobs = []
  for experiment in args.experiments:
    for seed in range(args.seeds or SEEDS[experiment]):
      for method in METHODS[experiment]:
        out = args.runs / f"{experiment}_{method.replace(' ', '')}_{seed}.json"
        steps = args.steps or STEPS[experiment]
        if not is_done(out, steps):
          jobs.append((experiment, method, seed, steps, args.threads, out))
  print(len(jobs), "runs to do")
  if jobs:
    # a new process for every run: nothing is shared between runs
    with mp.get_context("spawn").Pool(min(args.jobs, len(jobs)),
                                      maxtasksperchild=1) as pool:
      for _ in pool.imap_unordered(one_run, jobs, chunksize=1):
        pass
  runs = [json.loads(p.read_text()) for p in sorted(args.runs.glob("*.json"))]
  args.out.parent.mkdir(parents=True, exist_ok=True)
  args.out.write_text(json.dumps({
      "runs": runs, "eval_seed": EVAL_SEED, "eval_episodes": EVAL_EPISODES}))
  print("Saved", args.out)


def is_done(path, steps):
  """True if this run has been saved; stops if it was saved for another
  number of steps, so that trial runs never end up in the results."""
  if not path.exists():
    return False
  saved = json.loads(path.read_text())["steps"]
  if saved != steps:
    raise SystemExit(f"{path} was made with {saved} steps, not {steps}. "
                     "Delete it or choose another --runs folder.")
  return True


if __name__ == "__main__":
  main()
