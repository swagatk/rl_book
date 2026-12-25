"""
Run the Chapter 8 experiments. Every run (one method, one training seed)
is saved as soon as it finishes to runs/, and runs that are already there
are skipped, so an interrupted batch can be continued. When all runs are
done they are merged, with provenance, into results/sac_results.json.
make_table.py and make_figures.py turn that file into the table and
figures.

Usage (from this folder):
  python run_experiments.py --experiments pendulum --jobs 2
"""
import argparse
import json
import multiprocessing as mp
import os
import pathlib
import time

HERE = pathlib.Path(__file__).resolve().parent
# experiment -> (environment, options, steps, number of seeds)
EXPERIMENTS = {
    "pendulum": ("Pendulum-v1", {}, 20_000, 5),
    "lunarlander": ("LunarLander-v3", {"continuous": True}, 200_000, 5),
    "fetch": ("FetchReachDense-v4", {}, 20_000, 5)}
METHODS = ["SAC", "SAC with a value network", "SAC, goal hidden"]
EVAL_EPISODES, EVAL_SEED = 100, 10_000


def all_settings(experiment):
  """Every setting of the agent, with its default values."""
  import inspect
  from sac import SACAgent
  from settings import SETTINGS
  result = {k: p.default
            for k, p in inspect.signature(SACAgent).parameters.items()
            if p.default is not p.empty and k != "seed"}
  result.update(SETTINGS[EXPERIMENTS[experiment][0]],
                target_entropy="-number of actions")
  return json.loads(json.dumps(result))        # as it will be read back


def one_run(job):
  experiment, method, seed, steps, out = job
  import tensorflow as tf
  # one thread per run, so that several runs do not disturb each other
  tf.config.threading.set_intra_op_parallelism_threads(1)
  tf.config.threading.set_inter_op_parallelism_threads(1)
  from sac import SACAgent, train_sac
  from sac_utils import evaluate, make_env, provenance, seed_everything
  from sac_value import SACValueAgent
  from settings import SETTINGS
  seed_everything(seed)
  start = time.perf_counter()
  name, options, _, _ = EXPERIMENTS[experiment]
  env = make_env(name, hide_goal="hidden" in method, **options)
  cls = SACValueAgent if "value" in method else SACAgent
  agent = cls(env.observation_space.shape[0], env.action_space.shape[0],
              seed=seed, **SETTINGS[name])
  end_steps, scores, alphas = train_sac(env, agent, steps, seed)
  train_seconds = time.perf_counter() - start
  result = evaluate(env, agent.greedy, EVAL_EPISODES, EVAL_SEED)
  result.update(experiment=experiment, method=method,
                order=METHODS.index(method), seed=seed, steps=steps,
                settings=all_settings(experiment), end_steps=end_steps,
                train_returns=[round(x, 3) for x in scores],
                alphas=[round(x, 5) for x in alphas],
                train_seconds=round(train_seconds, 1),
                seconds=round(time.perf_counter() - start, 1),
                provenance=dict(provenance(), threads=1))
  tmp = out.with_suffix(".tmp")
  tmp.write_text(json.dumps(result))
  tmp.rename(out)
  print(f"{experiment:12s} {method:25s} seed {seed}: mean return "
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
  parser.add_argument("--runs", type=pathlib.Path, default=HERE / "runs")
  parser.add_argument("--out", type=pathlib.Path,
                      default=HERE / "results" / "sac_results.json")
  args = parser.parse_args()
  args.runs.mkdir(parents=True, exist_ok=True)
  jobs = []
  for experiment in args.experiments:
    _, _, steps, n_seeds = EXPERIMENTS[experiment]
    steps = args.steps or steps
    for seed in range(args.seeds or n_seeds):
      for method in args.methods:
        if "hidden" in method and experiment != "fetch":
          continue                             # there is no goal to hide
        name = "".join(c for c in method if c.isalnum())
        out = args.runs / f"{experiment}_{name}_{seed}.json"
        if not is_done(out, steps, all_settings(experiment)):
          jobs.append((experiment, method, seed, steps, out))
  jobs.sort(key=lambda job: -job[3])            # the longest runs first
  print(len(jobs), "runs to do", flush=True)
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


if __name__ == "__main__":
  main()
