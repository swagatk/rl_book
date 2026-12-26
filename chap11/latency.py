"""
How long does it take to compute one chunk? Compares ACT, DDPM and DDIM on
one CPU thread, with untrained networks of the size used in the book (the
time does not depend on the weights). Saves results/latency.json.

Usage (from this folder):  python latency.py
"""
import json
import os
import pathlib
import time

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

import numpy as np
import tensorflow as tf

HERE = pathlib.Path(__file__).resolve().parent


def milliseconds(f, n=300):
  """Median and 90th percentile of n calls, after some warm-up calls."""
  for _ in range(20):
    f()
  times = []
  for _ in range(n):
    t = time.perf_counter()
    f()
    times.append(1000 * (time.perf_counter() - t))
  return dict(median=round(float(np.median(times)), 3),
              p90=round(float(np.percentile(times, 90)), 3))


def main():
  tf.config.threading.set_intra_op_parallelism_threads(1)
  tf.config.threading.set_inter_op_parallelism_threads(1)
  from diffusion import DiffusionAgent
  from act import ACTAgent
  from experts import PickExpert, collect, make_env
  from sac_utils import provenance
  demos = collect(make_env("FetchPickAndPlace-v4"), PickExpert(), 1)
  state = demos[0][0][0]
  act, dp = ACTAgent(28, 4), DiffusionAgent(28, 4)
  act.set_data(demos)
  dp.set_data(demos)
  result = {"ACT": milliseconds(lambda: act.predict(state))}
  for name, n, eta in [("DDPM 50", None, 1.0), ("DDIM 10", 10, 0.0),
                       ("DDIM 5", 5, 0.0), ("DDIM 2", 2, 0.0)]:
    dp.set_sampler(n, eta)
    result[name] = milliseconds(lambda: dp.predict(state[None]))
  cpu = [line.split(":")[1].strip() for line in open("/proc/cpuinfo")
         if line.startswith("model name")][:1]
  out = HERE / "results" / "latency.json"
  out.parent.mkdir(exist_ok=True)
  out.write_text(json.dumps(dict(milliseconds=result, cpu=cpu, threads=1,
                                 provenance=provenance()), indent=1))
  print(json.dumps(result, indent=1))


if __name__ == "__main__":
  main()
