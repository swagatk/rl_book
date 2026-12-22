import gymnasium as gym
from dqn_utils import evaluate, seed_everything
from dqn import DQNPERAgent, dense_q_network, train
from mountain_car import EnergyShaping

seed_everything(0)
env = EnergyShaping(gym.make("MountainCar-v0"), scale=30.0)
agent = DQNPERAgent(dense_q_network(obs_shape=(2,), n_actions=3),
                    lr=1e-3, train_every=4, b_steps=12_500, seed=0)
end_steps, returns = train(env, agent, n_steps=50_000)
first = next((t for t, r in zip(end_steps, returns) if r > -200), None)
print("First success after", first, "steps")
result = evaluate(gym.make("MountainCar-v0"), agent.greedy, 100)
print(f"Greedy policy: mean return {result['mean_return']:.1f}, "
      f"flag reached in {result['terminated_rate']:.0%} of episodes")
