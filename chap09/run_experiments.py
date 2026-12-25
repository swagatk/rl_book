"""
Run the Chapter 9 experiments. Every run (one method, one training seed)
is saved as soon as it finishes to runs/, and runs that are already there
are skipped, so an interrupted batch can be continued. At the end they
are merged into results/mbrl_results.json. make_table.py and
make_figures.py turn that file into the tables and figures.

Usage (from this folder):
  python run_experiments.py --experiments taxi frozenlake --jobs 2
"""
import argparse
import inspect
import json
import multiprocessing as mp
import os
import pathlib
import time

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
EVAL_SEED = 10_000
EVAL_EPISODES = {"tabular": 1000, "deep": 100}


def arguments(cls, **given):
  """All settings of an agent: the default values and the given ones."""
  result = {}
  for c in reversed(cls.__mro__):
    if "__init__" in vars(c) and c is not object:
      result.update({k: p.default for k, p in
                     inspect.signature(c.__init__).parameters.items()
                     if p.default is not p.empty})
  result.update(given)
  result.pop("seed", None)
  return json.loads(json.dumps(result, default=repr))


def planned(experiment, method):
  """What settings.py says about this run; saved with the run."""
  from settings import CATEGORICAL, DEEP, SEARCH, TABULAR
  if experiment in TABULAR:
    name, options, episodes, settings, methods = TABULAR[experiment]
    cls, n_planning = methods[method]
    result = [name, options, episodes, settings, cls.__name__, n_planning]
  else:
    result = [DEEP[experiment][method],
              CATEGORICAL if "categorical" in method
              else SEARCH.get(method.split(", ")[-1], {})]
  return json.loads(json.dumps(result))


def is_done(path, plan):
  """True if this run has been saved; stops if it was saved with another
  plan, so that trial runs never end up in the results."""
  if not path.exists():
    return False
  if json.loads(path.read_text())["plan"] != plan:
    raise SystemExit(f"{path} was made with other settings. Delete it or "
                     "choose another --runs folder.")
  return True


def tabular_run(experiment, method, seed):
  import gymnasium as gym
  from settings import TABULAR
  import dynaq  # noqa: F401  (makes the scripts of Chapter 4 available)
  from td_utils import run_episodes
  name, options, episodes, settings, methods = TABULAR[experiment]
  cls, n_planning = methods[method]
  env = gym.make(name, **options)
  agent = cls(env, n_planning, seed=seed, **settings)
  start = time.perf_counter()
  returns = agent.train(episodes)
  seconds = time.perf_counter() - start
  # the same episodes as in Chapters 2 and 4
  result = run_episodes(env, agent.greedy, EVAL_EPISODES["tabular"], seed=0)
  return dict(result, train_returns=[float(x) for x in returns],
              episodes=episodes, train_seconds=seconds,
              settings=arguments(cls, n_planning=n_planning, **settings))


class TruePendulum:
  """The equations of Pendulum-v1 in place of the learned model."""
  n_models = 1

  def predict(self, k, s, a):
    import tensorflow as tf
    angle, speed = tf.atan2(s[:, 1], s[:, 0]), s[:, 2]
    u = 2.0 * a[:, 0]
    reward = -(angle**2 + 0.1 * speed**2 + 0.001 * u**2)
    speed = tf.clip_by_value(
        speed + (15.0 * tf.sin(angle) + 3.0 * u) * 0.05, -8.0, 8.0)
    angle += 0.05 * speed
    return tf.stack([tf.cos(angle), tf.sin(angle), speed], 1), reward


def model_errors(model, n=100, horizon=50, seed=30_000):
  """Let the model predict `horizon` steps for n sequences of random
  actions. Returns the mean error of the angle in degrees after each step:
  for a prediction from the start state, averaged over the networks, and
  for predictions of a single step from the true state."""
  from mb_utils import make_env
  env, rng = make_env("Pendulum-v1"), np.random.default_rng(seed)
  actions = rng.uniform(-1, 1, (n, horizon, 1)).astype(np.float32)
  true = np.zeros((n, horizon + 1, 3), np.float32)
  for i in range(n):
    true[i, 0] = env.reset(seed=seed + i)[0]
    for t in range(horizon):
      true[i, t + 1] = env.step(actions[i, t])[0]

  def error(pred, t):
    angle = lambda s: np.arctan2(s[:, 1], s[:, 0])
    d = angle(np.asarray(pred)) - angle(true[:, t])
    return np.degrees(np.abs((d + np.pi) % (2 * np.pi) - np.pi)).mean()
  free = np.zeros((model.n_models, horizon))
  one_step = np.zeros((model.n_models, horizon))
  for k in range(model.n_models):
    s = true[:, 0]
    for t in range(horizon):
      one_step[k, t] = error(model.predict(k, true[:, t], actions[:, t])[0],
                             t + 1)
      s = model.predict(k, s, actions[:, t])[0]
      free[k, t] = error(s, t + 1)
  return dict(horizon=horizon, free=free.mean(axis=0).round(4).tolist(),
              one_step=one_step.mean(axis=0).round(4).tolist())


def deep_run(experiment, method, seed):
  import tensorflow as tf
  # one thread per run, so that several runs do not disturb each other
  tf.config.threading.set_intra_op_parallelism_threads(1)
  tf.config.threading.set_inter_op_parallelism_threads(1)
  from dreamer import DreamerAgent, train_dreamer
  from mb_utils import evaluate, evaluate_agent, make_env, seed_everything
  from planner import PlanningAgent, train_planner
  from rssm import Categorical
  from sac import SACAgent, train_sac
  from settings import CATEGORICAL, DEEP, SEARCH
  steps = DEEP[experiment][method]
  seed_everything(seed)
  env = make_env("Pendulum-v1", hide_velocity=experiment == "hidden",
                 n_stack=2 if "two obs" in method else 1)
  n_states, extra = env.observation_space.shape[0], {}
  start = time.perf_counter()
  if "Planning" in method:
    options = dict(SEARCH.get(method.split(", ")[-1], {}))
    if "one network" in method:
      options["n_models"] = 1
    agent = PlanningAgent(n_states, 1, seed=seed, **options)
    if "true model" in method:
      agent.model = TruePendulum()
      end_steps, scores = [], []
    else:
      errors = {}

      def after_episode(i):
        if i in (0, steps // 200 - 1):
          errors[str(i + 1)] = model_errors(agent.model)
      end_steps, scores = train_planner(env, agent, steps // 200, seed,
                                        after_episode)
      extra["model_errors"] = errors
    settings = arguments(PlanningAgent, **options)
  elif "Dreamer" in method:
    categorical = "categorical" in method
    options = dict(CATEGORICAL) if categorical else {}
    agent = DreamerAgent(n_states, 1, seed=seed,
                         latent=Categorical() if categorical else None,
                         **options)
    end_steps, scores, losses = train_dreamer(env, agent, steps, seed)
    # mean of the three parts of the model's loss in 50 blocks
    extra["losses"] = [
        [round(float(x), 5) for x in np.mean(block, axis=0)]
        for block in np.array_split(np.array(losses), 50)]
    settings = arguments(DreamerAgent, latent=method, **options)
  else:
    agent = SACAgent(n_states, 1, seed=seed)
    end_steps, scores, _ = train_sac(env, agent, steps, seed)
    settings = arguments(SACAgent)
  seconds = time.perf_counter() - start
  n = EVAL_EPISODES["deep"]
  result = (evaluate(env, agent.greedy, n, EVAL_SEED) if "SAC" in method
            else evaluate_agent(env, agent, n, EVAL_SEED))
  return dict(mean_return=result["mean_return"], returns=result["returns"],
              steps=steps, end_steps=end_steps,
              train_returns=[round(x, 3) for x in scores],
              train_seconds=seconds, settings=settings, **extra)


def one_run(job):
  experiment, method, order, seed, out = job
  from mb_utils import provenance
  from settings import TABULAR
  start = time.perf_counter()
  run = tabular_run if experiment in TABULAR else deep_run
  result = run(experiment, method, seed)
  result.update(plan=planned(experiment, method), experiment=experiment,
                method=method, order=order, seed=seed,
                train_seconds=round(result["train_seconds"], 1),
                seconds=round(time.perf_counter() - start, 1),
                provenance=dict(provenance(), threads=1))
  tmp = out.with_suffix(".tmp")
  tmp.write_text(json.dumps(result))
  tmp.rename(out)
  print(f"{experiment:10s} {method:28s} seed {seed}: mean return "
        f"{result['mean_return']:8.2f} ({result['seconds']:.0f} s)",
        flush=True)


def main():
  from settings import DEEP, SEEDS, TABULAR
  names = [*TABULAR, *DEEP]
  parser = argparse.ArgumentParser()
  parser.add_argument("--experiments", nargs="+", default=names, choices=names)
  parser.add_argument("--seeds", type=int, default=None,
                      help="number of training seeds (default: as in the book)")
  parser.add_argument("--jobs", type=int, default=os.cpu_count())
  parser.add_argument("--runs", type=pathlib.Path, default=HERE / "runs")
  parser.add_argument("--out", type=pathlib.Path,
                      default=HERE / "results" / "mbrl_results.json")
  args = parser.parse_args()
  args.runs.mkdir(parents=True, exist_ok=True)
  jobs = []
  for experiment in args.experiments:
    tabular = experiment in TABULAR
    methods = TABULAR[experiment][4] if tabular else DEEP[experiment]
    seeds = args.seeds or SEEDS[experiment]
    for order, method in enumerate(methods):
      for seed in range(seeds):
        name = "".join(c for c in method if c.isalnum())
        out = args.runs / f"{experiment}_{name}_{seed}.json"
        if not is_done(out, planned(experiment, method)):
          jobs.append((experiment, method, order, seed, out))
  print(len(jobs), "runs to do", flush=True)
  if jobs:
    # a new process for every run: nothing is shared between runs
    with mp.get_context("spawn").Pool(min(args.jobs, len(jobs)),
                                      maxtasksperchild=1) as pool:
      for _ in pool.imap_unordered(one_run, jobs, chunksize=1):
        pass
  runs = [json.loads(p.read_text()) for p in sorted(args.runs.glob("*.json"))]
  args.out.parent.mkdir(parents=True, exist_ok=True)
  args.out.write_text(json.dumps(dict(
      runs=runs, eval_seed=EVAL_SEED, eval_episodes=EVAL_EPISODES)))
  print("Saved", args.out)


if __name__ == "__main__":
  main()
