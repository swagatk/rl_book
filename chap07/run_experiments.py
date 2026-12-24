"""
Run the Chapter 7 experiments. Every run (one method, one training seed)
is saved as soon as it finishes to runs/, and runs that are already there
are skipped, so an interrupted batch can be continued. When all runs are
done they are merged, with provenance, into results/ac_results.json.
make_table.py and make_figures.py turn that file into the table and
figures.

An A3C run starts several processes of its own, so by default the A3C
runs are done one after the other, when the other runs have finished.

Usage (from this folder):
  python run_experiments.py --experiments cartpole --jobs 2
"""
import argparse
import concurrent.futures as cf
import json
import multiprocessing as mp
import os
import pathlib
import time

HERE = pathlib.Path(__file__).resolve().parent
# experiment -> (environment, steps, number of seeds)
EXPERIMENTS = {"cartpole": ("CartPole-v1", 100_000, 5),
               "lunarlander": ("LunarLander-v3", 500_000, 5)}
METHODS = ["One-step actor-critic", "A2C", "A3C"]
EVAL_EPISODES, EVAL_SEED = 100, 10_000


def all_settings(experiment, method):
  """Every setting of a method, with the default values of the agent."""
  import inspect
  from a2c import A2CAgent
  from actor_critic import ACAgent
  from settings import A2C, ACTOR_CRITIC, HORIZON, N_ENVS
  env_name = EXPERIMENTS[experiment][0]
  one_step = method == "One-step actor-critic"
  parameters = inspect.signature(ACAgent if one_step else A2CAgent).parameters
  result = {k: p.default for k, p in parameters.items()
            if p.default is not p.empty and k != "seed"}
  result.update((ACTOR_CRITIC if one_step else A2C)[env_name])
  if not one_step:
    result.update(horizon=HORIZON, n_envs=N_ENVS)
  return json.loads(json.dumps(result))        # as it will be read back


def one_run(job):
  experiment, method, seed, steps, out = job
  import tensorflow as tf
  # one thread per run is best for these small networks
  tf.config.threading.set_intra_op_parallelism_threads(1)
  tf.config.threading.set_inter_op_parallelism_threads(1)
  import gymnasium as gym
  from ac_utils import evaluate, provenance, seed_everything
  from settings import A2C, ACTOR_CRITIC, HORIZON, N_ENVS
  seed_everything(seed)
  start = time.perf_counter()
  env_name = EXPERIMENTS[experiment][0]
  env = gym.make(env_name)
  sizes = dict(n_inputs=env.observation_space.shape[0],
               n_actions=int(env.action_space.n))
  if method == "One-step actor-critic":
    from actor_critic import ACAgent, train_actor_critic
    agent = ACAgent(**sizes, **ACTOR_CRITIC[env_name], seed=seed)
    end_steps, scores = train_actor_critic(env, agent, steps, seed=seed)
    info = dict(steps=steps, updates=steps)
  else:
    from a2c import A2CAgent, train_a2c
    from a3c import train_a3c
    if method == "A2C":
      agent = A2CAgent(**sizes, **A2C[env_name], seed=seed)
      envs = [gym.make(env_name) for _ in range(N_ENVS)]
      end_steps, scores = train_a2c(envs, agent, steps, HORIZON, seed)
      info = dict(steps=-(-steps // (HORIZON * N_ENVS)) * HORIZON * N_ENVS,
                  updates=-(-steps // (HORIZON * N_ENVS)))
    else:
      agent, end_steps, scores, info = train_a3c(
          env_name, dict(sizes, **A2C[env_name]), steps, N_ENVS, HORIZON,
          seed)
  train_seconds = time.perf_counter() - start
  result = evaluate(env, agent.greedy, EVAL_EPISODES, EVAL_SEED)
  result.update(experiment=experiment, method=method,
                order=METHODS.index(method), seed=seed, steps=steps,
                settings=all_settings(experiment, method), info=info, end_steps=end_steps,
                train_returns=[round(x, 3) for x in scores],
                train_seconds=round(train_seconds, 1),
                seconds=round(time.perf_counter() - start, 1),
                provenance=provenance())
  tmp = out.with_suffix(".tmp")
  tmp.write_text(json.dumps(result))
  tmp.rename(out)
  print(f"{experiment:12s} {method:22s} seed {seed}: mean return "
        f"{result['mean_return']:.1f} ({result['seconds']:.0f} s)", flush=True)


def is_done(path, steps, settings):
  """True if this run has been saved; stops if it was saved for another
  number of steps or other settings, so that trial runs never end up in
  the results."""
  if not path.exists():
    return False
  saved = json.loads(path.read_text())
  if (saved["steps"], saved["settings"]) != (steps, settings):
    raise SystemExit(f"{path} was made with {saved['steps']} steps and "
                     f"{saved['settings']}, not {steps} steps and {settings}. "
                     "Delete it or choose another --runs folder.")
  return True


def run_jobs(jobs, n_processes):
  if not jobs:
    return
  # a new process for every run: nothing is shared between runs. (The
  # processes of mp.Pool may not start others, as A3C has to do.)
  with cf.ProcessPoolExecutor(min(n_processes, len(jobs)),
                              mp_context=mp.get_context("spawn"),
                              max_tasks_per_child=1) as pool:
    for future in cf.as_completed([pool.submit(one_run, j) for j in jobs]):
      future.result()                  # raises the error of a failed run


def main():
  parser = argparse.ArgumentParser()
  parser.add_argument("--experiments", nargs="+", default=list(EXPERIMENTS),
                      choices=list(EXPERIMENTS))
  parser.add_argument("--methods", nargs="+", default=METHODS,
                      choices=METHODS)
  parser.add_argument("--seeds", type=int, default=None,
                      help="number of training seeds (default: as in the book)")
  parser.add_argument("--steps", type=int, default=None)
  parser.add_argument("--jobs", type=int, default=os.cpu_count())
  parser.add_argument("--a3c-jobs", type=int, default=1,
                      help="number of A3C runs at the same time")
  parser.add_argument("--runs", type=pathlib.Path, default=HERE / "runs")
  parser.add_argument("--out", type=pathlib.Path,
                      default=HERE / "results" / "ac_results.json")
  args = parser.parse_args()
  args.runs.mkdir(parents=True, exist_ok=True)
  jobs = []
  for experiment in args.experiments:
    _, steps, n_seeds = EXPERIMENTS[experiment]
    steps = args.steps or steps
    for seed in range(args.seeds or n_seeds):
      for method in args.methods:
        name = "".join(c for c in method if c.isalnum())
        out = args.runs / f"{experiment}_{name}_{seed}.json"
        if not is_done(out, steps, all_settings(experiment, method)):
          jobs.append((experiment, method, seed, steps, out))
  print(len(jobs), "runs to do", flush=True)
  run_jobs([j for j in jobs if j[1] != "A3C"], args.jobs)
  run_jobs([j for j in jobs if j[1] == "A3C"], args.a3c_jobs)
  runs = [json.loads(p.read_text()) for p in sorted(args.runs.glob("*.json"))]
  args.out.parent.mkdir(parents=True, exist_ok=True)
  args.out.write_text(json.dumps({
      "runs": runs, "eval_seed": EVAL_SEED, "eval_episodes": EVAL_EPISODES}))
  print("Saved", args.out)


if __name__ == "__main__":
  main()
