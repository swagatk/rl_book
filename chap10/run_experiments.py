"""
Run the Chapter 10 experiments. Every run (one policy, one training seed)
is saved as soon as it finishes to runs/, and runs that are already there
are skipped, so an interrupted batch can be continued. At the end they are
merged into results/act_results.json.

Usage (from this folder):  python run_experiments.py --jobs 4
"""
import argparse
import json
import multiprocessing as mp
import os
import pathlib
import sys
import time

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.append(str(HERE.parent / "chap08"))


def planned(task, policy, chunk, options):
  """What settings.py says about this run; saved with the run."""
  from settings import N_DEMOS, TASKS, n_updates
  name, expert, expert_options, _ = TASKS[task]
  return json.loads(json.dumps(dict(
      env=name, expert=expert.__name__, expert_options=expert_options,
      chunk=chunk, options=options, n_demos=N_DEMOS,
      n_updates=n_updates(policy))))


def is_done(path, plan):
  """True if this run has been saved; stops if it was saved with another
  plan, so that trial runs never end up in the results."""
  if not path.exists():
    return False
  if json.loads(path.read_text())["plan"] != plan:
    raise SystemExit(f"{path} was made with other settings. Delete it or "
                     "choose another --runs folder.")
  return True


def probe(agent, env, expert):
  """The planned vertical movement of the gripper when it has just arrived
  above the cube: for z = 0 and for 20 random z."""
  from experts import run_episode
  expert.reset(np.random.default_rng(0))
  phases = []

  def act(s):
    a = expert.act(s)
    phases.append(expert.phase)
    return a
  states = run_episode(env, act, 200_000)[0]
  state, rng = states[phases.index(1)], np.random.default_rng(0)
  zs = [np.float32(rng.normal(size=(1, agent.net.n_z))) for _ in range(20)]
  return dict(zero=agent.predict(state)[:, 2].tolist(),
              random=[agent.predict(state, z)[:, 2].tolist() for z in zs])


def one_run(job):
  task, policy, chunk, options, seed, out = job
  import tensorflow as tf
  # one thread per run, so that several runs do not disturb each other
  tf.config.threading.set_intra_op_parallelism_threads(1)
  tf.config.threading.set_inter_op_parallelism_threads(1)
  from act import ACTAgent, Runner
  from experts import collect, evaluate, make_env
  from sac_utils import provenance, seed_everything
  from settings import N_DEMOS, TASKS, n_updates
  start = time.perf_counter()
  seed_everything(seed)
  name, expert, expert_options, _ = TASKS[task]
  env, expert = make_env(name), expert(**expert_options)
  demos = collect(env, expert, N_DEMOS, seed)
  agent = ACTAgent(env.observation_space.shape[0], env.action_space.shape[0],
                   chunk, seed=seed, **options)
  agent.set_data(demos)
  t = time.perf_counter()
  losses = agent.fit(n_updates(policy))
  train_seconds = time.perf_counter() - t
  runners = {"whole chunk": Runner(agent)}
  if chunk > 1:
    runners["first action"] = Runner(agent, n_execute=1)
    runners["ensemble"] = Runner(agent, ensemble=True)
  results = {k: evaluate(env, r) for k, r in runners.items()}
  result = dict(
      task=task, policy=policy, chunk=chunk, seed=seed, results=results,
      losses=[[round(float(x), 5) for x in block.mean(axis=0)]
              for block in np.array_split(losses, 50)],
      demo_steps=sum(len(s) for s, _ in demos),
      plan=planned(task, policy, chunk, options),
      train_seconds=round(train_seconds, 1),
      seconds=round(time.perf_counter() - start, 1),
      provenance=dict(provenance(), threads=1))
  if task == "hesitant" and chunk == 20:
    result["probe"] = probe(agent, env, expert)
  tmp = out.with_suffix(".tmp")
  tmp.write_text(json.dumps(result))
  tmp.rename(out)
  print(f"{task:9s} {policy:18s} chunk {chunk:2d} seed {seed}: " + ", ".join(
      f"{k} {r['success_rate']:.2f}" for k, r in results.items())
      + f" ({result['seconds']:.0f} s)", flush=True)


def main():
  from settings import SEEDS, TASKS, runs
  parser = argparse.ArgumentParser()
  parser.add_argument("--tasks", nargs="+", default=list(TASKS),
                      choices=list(TASKS))
  parser.add_argument("--chunks", nargs="+", type=int, default=None,
                      help="only these chunk sizes (default: all)")
  parser.add_argument("--without-long", action="store_true",
                      help="leave out the runs with longer training")
  parser.add_argument("--seeds", type=int, default=SEEDS)
  parser.add_argument("--jobs", type=int, default=os.cpu_count())
  parser.add_argument("--runs", type=pathlib.Path, default=HERE / "runs")
  parser.add_argument("--out", type=pathlib.Path,
                      default=HERE / "results" / "act_results.json")
  args = parser.parse_args()
  args.runs.mkdir(parents=True, exist_ok=True)
  jobs = []
  for seed in range(args.seeds):
    for task, policy, chunk, options in runs():
      if args.without_long and "long" in policy:
        continue
      if task in args.tasks and chunk in (args.chunks or [chunk]):
        name = "".join(c for c in policy if c.isalnum())
        out = args.runs / f"{task}_{name}_{chunk}_{seed}.json"
        if not is_done(out, planned(task, policy, chunk, options)):
          jobs.append((task, policy, chunk, options, seed, out))
  print(len(jobs), "runs to do", flush=True)
  if jobs:
    # a new process for every run: nothing is shared between runs
    with mp.get_context("spawn").Pool(min(args.jobs, len(jobs)),
                                      maxtasksperchild=1) as pool:
      for _ in pool.imap_unordered(one_run, jobs, chunksize=1):
        pass
  results = [json.loads(p.read_text())
             for p in sorted(args.runs.glob("*.json"))]
  args.out.parent.mkdir(parents=True, exist_ok=True)
  args.out.write_text(json.dumps(dict(runs=results)))
  print("Saved", args.out)


if __name__ == "__main__":
  main()
