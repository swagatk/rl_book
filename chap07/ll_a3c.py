import gymnasium as gym
import numpy as np
from ac_utils import evaluate, seed_everything
from a3c import train_a3c

if __name__ == "__main__":       # needed when new processes are started
  seed_everything(0)
  agent, end_steps, scores, info = train_a3c(
      "LunarLander-v3", dict(n_inputs=8, n_actions=4, gamma=0.995),
      n_steps=500_000, n_workers=4)
  for block in np.array_split(scores, 5):
    print(f"{len(block)} episodes, mean return {np.mean(block):7.1f}")
  print(f"{info['updates']} updates; updates by other workers while a "
        f"gradient was computed: mean {info['mean_delay']:.1f}, "
        f"largest {info['max_delay']}")
  result = evaluate(gym.make("LunarLander-v3"), agent.greedy, 100)
  print(f"Greedy policy: mean return {result['mean_return']:.1f}")
