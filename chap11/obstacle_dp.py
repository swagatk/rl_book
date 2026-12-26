import numpy as np
from diffusion import DiffusionAgent, RecedingRunner
from baselines import Runner, SquaredErrorAgent
from experts import collect, evaluate
from obstacle import Obstacle, ObstacleExpert
from sac_utils import seed_everything

env, start = Obstacle(), np.array([0.0, -1.0, 0.0])
demos = collect(env, ObstacleExpert(), n_demos=50)
seed_everything(0)
clone = SquaredErrorAgent(n_states=3, n_actions=2)
clone.set_data(demos)
clone.fit(5000)
result = evaluate(env, Runner(clone))
print(f"squared error:    solved {result['success_rate']:.0%}")
policy = DiffusionAgent(n_states=3, n_actions=2, batch=64)
policy.set_data(demos)
policy.fit(10_000)
result = evaluate(env, RecedingRunner(policy))
print(f"Diffusion Policy: solved {result['success_rate']:.0%}")
plans = policy.predict(start[None], n=100)
left = np.mean(plans[:, :, 0].sum(axis=1) < 0)
print(f"100 plans for one state: {left:.0%} pass on the left")
