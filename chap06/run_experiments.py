"""
Run the Chapter 6 experiments. Every run (one method, one training seed)
is saved as soon as it finishes to runs/, and runs that are already there
are skipped, so an interrupted batch can be continued. When all runs are
done they are merged, with provenance, into results/pg_results.json.
make_table.py and make_figures.py turn that file into the table and
figures.

Usage (from this folder):
  python run_experiments.py --experiments cartpole pendulum --jobs 2
"""
import argparse
import json
import multiprocessing as mp
import os
import pathlib
import time

HERE = pathlib.Path(__file__).resolve().parent
# experiment -> (number of seeds, [(method, environment steps), ...])
EXPERIMENTS = {
    "cartpole": (5, [("REINFORCE", 100_000),
                     ("REINFORCE with baseline", 100_000)]),
    "pendulum": (5, [("DDPG", 20_000), ("PPO (clip)", 100_000),
                     ("PPO (KL penalty)", 100_000)]),
    "lunarlander": (3, [("REINFORCE with baseline", 500_000)]),
    "lunarlander_cont": (3, [("PPO (clip)", 300_000)])}
EVAL_EPISODES, EVAL_SEED = 100, 10_000


def one_run(job):
  experiment, method, order, seed, steps, out = job
  import tensorflow as tf
  # one thread per run is best for these small networks
  tf.config.threading.set_intra_op_parallelism_threads(1)
  tf.config.threading.set_inter_op_parallelism_threads(1)
  import gymnasium as gym
  from pg_utils import evaluate, provenance, seed_everything
  seed_everything(seed)
  start = time.perf_counter()
  if experiment == "cartpole":
    env = gym.make("CartPole-v1")
  elif experiment == "pendulum":
    env = gym.make("Pendulum-v1")
  else:
    env = gym.make("LunarLander-v3",
                   continuous=experiment == "lunarlander_cont")
  n_states = env.observation_space.shape[0]
  extra = {}
  if method.startswith("REINFORCE"):
    from reinforce import REINFORCEAgent, train_reinforce
    agent = REINFORCEAgent(n_states, env.action_space.n,
                           baseline="baseline" in method, seed=seed)
    end_steps, scores = train_reinforce(env, agent, steps, seed=seed)
  elif method == "DDPG":
    from ddpg import DDPGAgent, train_ddpg
    agent = DDPGAgent(n_states, env.action_space.high, seed=seed)
    end_steps, scores = train_ddpg(env, agent, steps, seed=seed)
  else:
    from lunarlander_ppo import HORIZON, SETTINGS
    from ppo import PPOAgent, train_ppo
    settings, horizon = dict(gamma=0.9), 2048
    if experiment == "lunarlander_cont":
      settings, horizon = SETTINGS, HORIZON
    agent = PPOAgent(n_states, env.action_space.high, seed=seed,
                     method="clip" if "clip" in method else "penalty",
                     **settings)
    end_steps, scores, kls = train_ppo(env, agent, steps, horizon, seed)
    extra = dict(kls=kls, log_std=agent.policy.log_std.numpy().tolist())
  result = evaluate(env, agent.greedy, EVAL_EPISODES, EVAL_SEED)
  result.update(experiment=experiment, method=method, order=order, seed=seed,
                steps=steps, end_steps=end_steps, train_returns=scores,
                seconds=round(time.perf_counter() - start, 1),
                provenance=provenance(), **extra)
  tmp = out.with_suffix(".tmp")
  tmp.write_text(json.dumps(result))
  tmp.rename(out)
  print(f"{experiment:16s} {method:24s} seed {seed}: mean return "
        f"{result['mean_return']:.1f} ({result['seconds']:.0f} s)", flush=True)


def main():
  parser = argparse.ArgumentParser()
  parser.add_argument("--experiments", nargs="+", default=list(EXPERIMENTS),
                      choices=list(EXPERIMENTS))
  parser.add_argument("--seeds", type=int, default=None,
                      help="number of training seeds (default: as in the book)")
  parser.add_argument("--steps", type=int, default=None)
  parser.add_argument("--jobs", type=int, default=os.cpu_count())
  parser.add_argument("--runs", type=pathlib.Path, default=HERE / "runs")
  parser.add_argument("--out", type=pathlib.Path,
                      default=HERE / "results" / "pg_results.json")
  args = parser.parse_args()
  args.runs.mkdir(parents=True, exist_ok=True)
  jobs = []
  for experiment in args.experiments:
    n_seeds, methods = EXPERIMENTS[experiment]
    for seed in range(args.seeds or n_seeds):
      for order, (method, steps) in enumerate(methods):
        name = "".join(c for c in method if c.isalnum())
        out = args.runs / f"{experiment}_{name}_{seed}.json"
        if not is_done(out, args.steps or steps):
          jobs.append((experiment, method, order, seed, args.steps or steps, out))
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
