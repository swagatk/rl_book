"""
Run the Chapter 12 experiments. Every run (one method, one number of
questions, one beta, one training seed) is saved as soon as it finishes to
runs/, and runs that are already there are skipped, so an interrupted batch
can be continued. At the end they are merged into results/rlhf_results.json.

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


def start_seeds(seed, part, n):
  """Starts of the pairs: other ones for every training seed and part
  (0, 1, 2: rounds of questions; 9: test of the reward model)."""
  return 10_000_000 * (part + 1) + 100_000 * seed + np.arange(n)


def true_reward(states):
  from balance import SPOT, fallen
  near = np.maximum(1 - np.abs(states[:, 1:, 0] - SPOT) / 2, 0)
  return np.where(fallen(states[:, 1:]), 0.0, near).astype(np.float32)


def accuracy(model, first, second):
  """How often the reward model orders two episodes as the true return."""
  from balance import true_return
  score = [np.sum(model.score(x), axis=1) for x in (first, second)]
  return float(np.mean((score[0] > score[1])
                       == (true_return(first) > true_return(second))))


def measure(policy, start, model, first_seed):
  """100 episodes of a policy, compared with the start policy."""
  from balance import Human, fallen, rollout, true_return
  from rlhf import log_probs
  from settings import N_EVAL
  seeds = first_seed + np.arange(N_EVAL)
  s, a, up = rollout(policy.act, seeds)
  # random numbers of their own: training seeds are small numbers
  s0 = rollout(start.copy(seed=12345).act, seeds)[0]
  ratio = up * (np.array(log_probs(policy.net, s[:, :-1], a))
                - np.array(log_probs(start.net, s[:, :-1], a)))
  result = dict(true=float(true_return(s).mean()),
                up=float(1 - fallen(s[:, -1]).mean()),
                preferred=float(Human().probability(s, s0).mean()),
                kl=float(ratio.sum(1).mean()),
                paths=np.round(s[:20, ::10, 0], 2).tolist())
  if model:
    result["learned"] = float(np.sum(model.score(s), axis=1).mean())
    result["learned_start"] = float(np.sum(model.score(s0), axis=1).mean())
  return result


def one_run(job):
  method, n_pairs, beta, seed, first_seed, out = job
  import tensorflow as tf
  # one thread per run, so that several runs do not disturb each other
  tf.config.threading.set_intra_op_parallelism_threads(1)
  tf.config.threading.set_inter_op_parallelism_threads(1)
  from balance import Human, ask, demonstrations, rollout, true_return
  from pg_utils import provenance, seed_everything
  from rlhf import Policy, RewardModel, clone, dpo, ppo
  from settings import N_DEMOS, ROUNDS, SHORT
  begin = time.perf_counter()
  seed_everything(seed)
  start = Policy(seed)
  clone(start, *demonstrations(N_DEMOS, seed), seed=seed)
  record, history, model = {}, [], None

  def log(states, r, log_ratio):
    history.append([float(true_return(states).mean()),
                    float(r.sum(1).mean()), float(log_ratio.sum(1).mean())])

  def learn_reward(winners, losers):
    keras_seed = 1000 + seed      # the same start for all methods
    tf.keras.utils.set_random_seed(keras_seed)
    model = RewardModel()
    model.fit(winners[0], losers[0], seed=seed)
    return model

  if n_pairs:
    seeds = start_seeds(seed, 0, n_pairs)
    human = Human(seed)
    winners, losers = ask(human, rollout(start.act, seeds),
                          rollout(start.act, seeds))
    model = learn_reward(winners, losers)
    x = np.concatenate([winners[0], losers[0]])[..., 0]
    record["compared"] = dict(          # places in the compared episodes
        range98=np.percentile(x, [1, 99]).round(3).tolist(),
        episodes=len(x), largest=round(float(np.abs(x).max()), 3),
        beyond=[int((x.max(1) > limit).sum()) for limit in (1.0, 1.5)])
    test = start_seeds(seed, 9, 500)
    record["accuracy"] = accuracy(model, rollout(start.act, test)[0],
                                  rollout(start.act, test)[0])
    grid = np.zeros((49, 2, 4), np.float32)
    grid[:, 1, 0] = np.linspace(-2.4, 2.4, 49)
    record["reward_at"] = np.array(model.score(grid))[:, 0].tolist()
  tf.keras.utils.set_random_seed(2000 + seed)
  policy = start.copy(seed)
  short = dict(gamma=SHORT) if method.endswith(str(SHORT)) else {}
  results = None
  if method in ("PPO", f"PPO, gamma {SHORT}"):
    ppo(policy, start, model.score, beta, seed=seed, log=log, **short)
  elif method in ("true reward", f"true reward, gamma {SHORT}"):
    ppo(policy, start, true_reward, beta, seed=seed, log=log, **short)
  elif method == "DPO":
    dpo(policy, start, winners, losers, beta, seed=seed)
  elif method == "DPO, longer":
    dpo(policy, start, winners, losers, beta, n_updates=20_000, seed=seed)
  elif method == "clone winners":
    policy = Policy(seed)
    clone(policy, *winners, seed=seed)
  elif method in ("PPO, rounds", "PPO, longer"):
    record["rounds"] = []
    for k in range(ROUNDS):
      # ask about the policy of the last round, or only train longer
      if k and method == "PPO, rounds":
        seeds = start_seeds(seed, k, n_pairs)
        new = ask(human, rollout(policy.act, seeds),
                  rollout(start.act, seeds))
        winners, losers = [[np.concatenate(x) for x in zip(old, more)]
                           for old, more in zip((winners, losers), new)]
        model = learn_reward(winners, losers)
      # PPO continues with the present policy; the KL penalty still
      # refers to the start policy
      ppo(policy, start, model.score, beta, seed=seed + 100 * k, log=log)
      record["rounds"].append(measure(policy, start, model, first_seed))
    results = record["rounds"][-1]
  elif method != "start":
    raise ValueError(method)
  record = dict(method=method, n_pairs=n_pairs, beta=beta, seed=seed,
                results=results or measure(policy, start, model, first_seed),
                history=np.round(history, 3).tolist(), **record,
                provenance=dict(provenance(), threads=1),
                seconds=round(time.perf_counter() - begin, 1))
  tmp = out.with_suffix(".tmp")
  tmp.write_text(json.dumps(record))
  tmp.rename(out)
  r = record["results"]
  print(f"{method:13s} pairs {n_pairs:4d} beta {beta} seed {seed}: "
        + " ".join(f"{k} {r[k]:.2f}" for k in
                   ("true", "up", "preferred", "kl", "learned",
                    "learned_start") if k in r)
        + f" ({record['seconds']:.0f} s)", flush=True)


def main():
  from settings import QUICK, RUNS, SEEDS
  parser = argparse.ArgumentParser()
  parser.add_argument("--quick", action="store_true",
                      help="only a selection of the runs")
  parser.add_argument("--seeds", type=int, default=SEEDS)
  parser.add_argument("--first-seed", type=int, default=0)
  parser.add_argument("--first-episode", type=int, default=30_000,
                      help="trial runs use other evaluation episodes")
  parser.add_argument("--jobs", type=int, default=os.cpu_count())
  parser.add_argument("--runs", type=pathlib.Path, default=HERE / "runs")
  parser.add_argument("--out", type=pathlib.Path,
                      default=HERE / "results" / "rlhf_results.json")
  args = parser.parse_args()
  args.runs.mkdir(parents=True, exist_ok=True)
  jobs = []
  for seed in range(args.first_seed, args.first_seed + args.seeds):
    for method, n_pairs, beta in QUICK if args.quick else RUNS:
      name = "".join(c for c in method if c.isalnum())
      out = args.runs / f"{name}_{n_pairs}_{beta}_{seed}.json"
      if not out.exists():
        jobs.append((method, n_pairs, beta, seed, args.first_episode, out))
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
