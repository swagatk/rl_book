"""
Run the Chapter 11 experiments. Every run (one policy, one task, one
training seed) is saved as soon as it finishes to runs/, and runs that are
already there are skipped, so an interrupted batch can be continued. At the
end they are merged into results/diffusion_results.json.

Usage (from this folder):  python run_experiments.py --jobs 4
"""
import argparse
import json
import multiprocessing as mp
import os
import pathlib
import time

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent


def planned(task, policy):
  """What settings.py says about this run; saved with the run."""
  from settings import BATCH, N_DEMOS, N_UPDATES, POLICIES, TASKS
  name, expert, expert_options = TASKS[task]
  kind, options = POLICIES[policy]
  return json.loads(json.dumps(dict(
      env=name, expert=expert.__name__, expert_options=expert_options,
      kind=kind, options=options, n_demos=N_DEMOS, n_updates=N_UPDATES,
      batch=BATCH)))


def is_done(path, plan):
  """True if this run has been saved; stops if it was saved with another
  plan, so that trial runs never end up in the results."""
  if not path.exists():
    return False
  if json.loads(path.read_text())["plan"] != plan:
    raise SystemExit(f"{path} was made with other settings. Delete it or "
                     "choose another --runs folder.")
  return True


def make_agent(kind, env, options, batch, seed):
  from act import ACTAgent
  from baselines import SquaredErrorAgent
  from diffusion import DiffusionAgent
  agent = {"diffusion": DiffusionAgent, "act": ACTAgent,
           "squared": SquaredErrorAgent}[kind]
  return agent(env.observation_space.shape[0], env.action_space.shape[0],
               batch=batch, seed=seed, **options)


def make_task_env(name):
  from experts import make_env
  from obstacle import Obstacle
  return Obstacle() if name == "Obstacle" else make_env(name)


def share_left(env, runner, n_episodes=100, seed=100_000):
  """How many of the solved episodes pass the obstacle on the left."""
  from experts import run_episode
  left = []
  for i in range(n_episodes):
    runner.reset()
    states, _, _, solved = run_episode(env, runner.act, seed + i)
    if solved:
      left.append(bool(states[np.abs(states[:, 1]).argmin(), 0] < 0))
  return float(np.mean(left)) if left else None


def evaluate_diffusion(env, agent):
  """All ways to execute the chunks with DDPM, and DDIM with few steps."""
  from diffusion import RecedingRunner
  from experts import evaluate
  from settings import DDIM
  half = max(agent.chunk // 2, 1)
  modes = {"whole chunk": (None, 1.0, agent.chunk)}
  if agent.chunk > 1:
    modes |= {"half chunk": (None, 1.0, half),
              "first action": (None, 1.0, 1)}
  modes |= {f"DDIM {n}": (n, 0.0, half) for n in DDIM}
  results = {}
  for name, (n_sample, eta, n_execute) in modes.items():
    agent.set_sampler(n_sample, eta)
    results[name] = evaluate(env, RecedingRunner(agent, n_execute))
  agent.set_sampler()
  return results


def predictions(agent, state, n=20):
  """n plans for one state; policies without randomness give one."""
  if hasattr(agent, "alpha_bar"):
    return agent.predict(np.repeat(state[None], agent.n_obs, axis=0), n)
  plans = [agent.predict(state)]
  if agent.net.cvae:            # the first one is z = 0
    from baselines import RandomZ
    random = RandomZ(agent)
    plans += [random.predict(state) for _ in range(n)]
  return np.array(plans)


def denoising(agent, state, n=100):
  """The same n chunks at some steps k of the denoising process."""
  x = np.float32((state - agent.scale[0]) / agent.scale[1])
  rng, path, result = np.random.default_rng(0), agent.path, {}
  noise = np.float32(rng.normal(
      size=(len(path), n, agent.chunk, agent.n_actions)))
  for k in (50, 30, 15, 0):
    agent.path = path[:np.flatnonzero(path == k)[0] + 1]
    chunks = agent.denoise(np.tile(x, (n, 1, 1)), noise[:len(agent.path)])
    result[k] = np.array(chunks).tolist()
  agent.path = path
  return result


def probe(task, env, agent):
  """Plans at the point of decision: at the start of the obstacle task, or
  when the gripper has arrived above the cube."""
  from experts import PickExpert, run_episode
  if task == "obstacle":
    state = np.array([0.0, -1.0, 0.0])
  else:
    expert, phases = PickExpert(True), []
    expert.reset(np.random.default_rng(0))

    def act(s):
      a = expert.act(s)
      phases.append(expert.phase)
      return a
    state = run_episode(env, act, 200_000)[0][phases.index(1)]
  result = dict(state=state.tolist(),
                plans=predictions(agent, state).tolist())
  if task == "obstacle" and hasattr(agent, "alpha_bar"):
    result["denoising"] = denoising(agent, state)
  return result


def one_run(job):
  task, policy, seed, out = job
  import tensorflow as tf
  # one thread per run, so that several runs do not disturb each other
  tf.config.threading.set_intra_op_parallelism_threads(1)
  tf.config.threading.set_inter_op_parallelism_threads(1)
  from settings import BATCH, N_DEMOS, N_UPDATES, POLICIES, TASKS
  from baselines import act_runners
  from diffusion import RecedingRunner
  from experts import collect, evaluate
  from sac_utils import provenance, seed_everything
  start = time.perf_counter()
  seed_everything(seed)
  name, expert, expert_options = TASKS[task]
  kind, options = POLICIES[policy]
  env = make_task_env(name)
  demos = collect(env, expert(**expert_options), N_DEMOS, seed)
  agent = make_agent(kind, env, options, BATCH, seed)
  agent.set_data(demos)
  t = time.perf_counter()
  losses = agent.fit(N_UPDATES).reshape(N_UPDATES, -1)
  train_seconds = time.perf_counter() - t
  if kind == "diffusion":
    results = evaluate_diffusion(env, agent)
    runners = {"whole chunk": RecedingRunner(agent)}
  else:
    runners = act_runners(agent)
    results = {k: evaluate(env, r) for k, r in runners.items()}
  result = dict(
      task=task, policy=policy, seed=seed, results=results,
      losses=[[round(float(x), 5) for x in block.mean(axis=0)]
              for block in np.array_split(losses, 50)],
      demo_steps=sum(len(s) for s, _ in demos),
      n_weights=int(sum(np.prod(w.shape)
                        for w in agent.net.trainable_variables)),
      plan=planned(task, policy), train_seconds=round(train_seconds, 1),
      provenance=dict(provenance(), threads=1))
  if task == "obstacle":
    result["share_left"] = {k: share_left(env, r)
                            for k, r in runners.items()}
    result["demos_left"] = float(np.mean(
        [s[np.abs(s[:, 1]).argmin(), 0] < 0 for s, _ in demos]))
  if task in ("obstacle", "hesitant") and agent.chunk > 1:
    result["probe"] = probe(task, env, agent)
  result["seconds"] = round(time.perf_counter() - start, 1)
  tmp = out.with_suffix(".tmp")
  tmp.write_text(json.dumps(result))
  tmp.rename(out)
  print(f"{task:9s} {policy:20s} seed {seed}: " + ", ".join(
      f"{k} {r['success_rate']:.2f}" for k, r in results.items())
      + f" ({result['seconds']:.0f} s)", flush=True)


def main():
  from settings import QUICK, RUNS, SEEDS
  parser = argparse.ArgumentParser()
  parser.add_argument("--quick", action="store_true",
                      help="only a selection of the runs")
  parser.add_argument("--seeds", type=int, default=SEEDS)
  parser.add_argument("--jobs", type=int, default=os.cpu_count())
  parser.add_argument("--runs", type=pathlib.Path, default=HERE / "runs")
  parser.add_argument("--out", type=pathlib.Path,
                      default=HERE / "results" / "diffusion_results.json")
  args = parser.parse_args()
  args.runs.mkdir(parents=True, exist_ok=True)
  jobs = []
  for seed in range(args.seeds):
    for task, policy in QUICK if args.quick else RUNS:
      name = "".join(c for c in policy if c.isalnum())
      out = args.runs / f"{task}_{name}_{seed}.json"
      if not is_done(out, planned(task, policy)):
        jobs.append((task, policy, seed, out))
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
