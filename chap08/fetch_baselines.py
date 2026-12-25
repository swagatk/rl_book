"""
Simple policies on FetchReachDense-v4, on the 100 evaluation episodes:
no movement, random actions, and a controller that moves straight to the
goal. The result goes to results/fetch_baselines.json.
"""
import json
import pathlib

import numpy as np

from sac_utils import evaluate, make_env, provenance

OUT = pathlib.Path(__file__).resolve().parent / "results"
rng = np.random.default_rng(0)


def controller(s):              # s[:3]: gripper, s[3:6]: goal
  move = np.clip(10 * (s[3:6] - s[:3]), -1, 1)
  return np.append(move, 0).astype(np.float32)


POLICIES = {"no movement": lambda s: np.zeros(4, np.float32),
            "random actions": lambda s: rng.uniform(-1, 1, 4).astype(
                np.float32),
            "controller": controller}

if __name__ == "__main__":
  env = make_env("FetchReachDense-v4")
  starts = [env.reset(seed=10_000 + i)[0] for i in range(100)]
  distances = [float(np.linalg.norm(s[:3] - s[3:6])) for s in starts]
  results = {name: evaluate(env, f) for name, f in POLICIES.items()}
  for name, r in results.items():
    print(f"{name:15s} mean return {r['mean_return']:6.2f}, "
          f"success rate {r['success_rate']:.2f}")
  print("median distance at the start (cm):",
        round(100 * float(np.median(distances)), 1))
  OUT.mkdir(exist_ok=True)
  (OUT / "fetch_baselines.json").write_text(json.dumps(
      dict(results=results, start_distances=distances,
           provenance=provenance())))
