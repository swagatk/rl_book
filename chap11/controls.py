"""
Control experiments for the comparison of ACT and Diffusion Policy:
* ACT with the training of Diffusion Policy (falling learning rate and
  average of the weights),
* ACT whose loss also counts the repeated actions after the end of an
  episode, as that of Diffusion Policy does,
* ACT that draws a new z in every step,
* how the failed episodes of the obstacle task end.
The other policies are trained again exactly as in run_experiments.py.
Saves results/controls.json.

Usage (from this folder):  python controls.py --jobs 4
"""
import argparse
import json
import multiprocessing as mp
import os
import pathlib

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

import keras
import numpy as np

import diffusion  # noqa: F401  (finds the folder of Chapter 10)
from act import ACTAgent, Runner
from baselines import RandomZ, act_runners

HERE = pathlib.Path(__file__).resolve().parent


class SameTrainingACT(ACTAgent):
  """ACT, trained with the optimiser of DiffusionAgent.fit."""
  def fit(self, n_updates):
    # one pass creates the weights, which the optimiser needs
    state, actions, valid = [x[:1] for x in self.data]
    self.net.encode(state, actions, valid)
    self.net.decode(state, np.zeros((1, self.net.n_z), np.float32))
    weights = self.net.trainable_variables
    self.optimizer = keras.optimizers.Adam(
        keras.optimizers.schedules.CosineDecay(1e-3, n_updates),
        global_clipnorm=10.0, use_ema=True, ema_momentum=0.995)
    self.optimizer.build(weights)
    losses = super().fit(n_updates)
    self.optimizer.finalize_variable_values(weights)
    return losses


class PaddedACT(ACTAgent):
  """ACT that also learns the repeated actions after the end."""
  def set_data(self, demos):
    super().set_data(demos)
    self.data[2] = np.ones_like(self.data[2])


CONTROLS = {"ACT, same training": SameTrainingACT, "ACT, padded": PaddedACT}
RUNS = ([(task, "ACT, same training")
         for task in ("obstacle", "scripted", "hesitant", "lander")]
        + [(task, "ACT") for task in ("obstacle", "scripted", "hesitant")]
        + [("obstacle", policy) for policy in
           ("ACT, padded", "absolute error", "squared error", "Diffusion")])


def make_runners(agent):
  from diffusion import RecedingRunner
  if hasattr(agent, "alpha_bar"):    # in the order of run_experiments.py
    return {"whole chunk": RecedingRunner(agent),
            "half chunk": RecedingRunner(agent, agent.chunk // 2),
            "first action": RecedingRunner(agent, 1)}
  runners = act_runners(agent)
  if agent.net.cvae:
    runners["random z, first action"] = Runner(RandomZ(agent), 1)
  return runners


def endings(env, runner, n_episodes=100, seed=100_000):
  """Shares of the episodes on the obstacle task that reach the goal, that
  touch the obstacle, and that do neither in the available time."""
  from experts import run_episode
  from obstacle import RADIUS, STEP
  goal = crash = 0
  for i in range(n_episodes):
    runner.reset()
    states, actions, _, solved = run_episode(env, runner.act, seed + i)
    last = states[-1, :2] + STEP * np.clip(actions[-1], -1, 1)
    goal += solved
    crash += not solved and np.linalg.norm(last) < RADIUS
  return dict(success_rate=goal / n_episodes, crash=crash / n_episodes,
              missed=(n_episodes - goal - crash) / n_episodes)


def one_run(job):
  task, policy, seed = job
  import tensorflow as tf
  tf.config.threading.set_intra_op_parallelism_threads(1)
  tf.config.threading.set_inter_op_parallelism_threads(1)
  from settings import BATCH, N_DEMOS, N_UPDATES, POLICIES, TASKS
  from run_experiments import make_agent, make_task_env
  from experts import collect, evaluate
  from sac_utils import provenance, seed_everything
  seed_everything(seed)
  name, expert, expert_options = TASKS[task]
  env = make_task_env(name)
  demos = collect(env, expert(**expert_options), N_DEMOS, seed)
  if policy in CONTROLS:
    agent = CONTROLS[policy](env.observation_space.shape[0],
                             env.action_space.shape[0], batch=BATCH,
                             seed=seed)
  else:
    kind, options = POLICIES[policy]
    agent = make_agent(kind, env, options, BATCH, seed)
  agent.set_data(demos)
  losses = agent.fit(N_UPDATES).reshape(N_UPDATES, -1)
  test = endings if task == "obstacle" else evaluate
  results = {k: test(env, r) for k, r in make_runners(agent).items()}
  print(f"{task:9s} {policy:18s} seed {seed}: " + ", ".join(
      f"{k} {r['success_rate']:.2f}" for k, r in results.items()),
      flush=True)
  return dict(task=task, policy=policy, seed=seed, results=results,
              final_loss=losses[-400:].mean(axis=0).tolist(),
              provenance=dict(provenance(), threads=1))


def main():
  from settings import SEEDS
  parser = argparse.ArgumentParser()
  parser.add_argument("--jobs", type=int, default=os.cpu_count())
  parser.add_argument("--seeds", type=int, default=SEEDS)
  parser.add_argument("--out", type=pathlib.Path,
                      default=HERE / "results" / "controls.json")
  args = parser.parse_args()
  jobs = [(task, policy, s) for task, policy in RUNS
          for s in range(args.seeds)]
  with mp.get_context("spawn").Pool(min(args.jobs, len(jobs)),
                                    maxtasksperchild=1) as pool:
    runs = pool.map(one_run, jobs, chunksize=1)
  args.out.parent.mkdir(parents=True, exist_ok=True)
  args.out.write_text(json.dumps(dict(runs=runs), indent=1))
  print("Saved", args.out)


if __name__ == "__main__":
  main()
