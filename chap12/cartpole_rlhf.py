import numpy as np
from balance import Human, ask, demonstrations, rollout, true_return
from pg_utils import seed_everything
from rlhf import Policy, RewardModel, clone, dpo, ppo

seed_everything(0)
start = Policy()                                   # stage 1
clone(start, *demonstrations(100))
seeds = 3_000_000 + np.arange(500)                 # stage 2
winners, losers = ask(Human(), rollout(start.act, seeds),
                      rollout(start.act, seeds))
model = RewardModel()
model.fit(winners[0], losers[0])

policies = {"start": start}
for beta in [0.0, 0.1]:                           # stage 3
  policies[f"PPO, beta = {beta}"] = ppo(
      start.copy(), start, model.score, beta)
policies["DPO, beta = 0.1"] = start.copy()   # instead of 2 and 3
dpo(policies["DPO, beta = 0.1"], start, winners, losers, 0.1)

for name, policy in policies.items():
  states, _, up = rollout(policy.act, 30_000 + np.arange(100))
  learned = np.mean(model.score(states))
  print(f"{name:15s} learned reward {learned:.3f}"
        f"  true reward {true_return(states).mean():.2f}"
        f"  still up {up[:, -1].mean():.0%}")
