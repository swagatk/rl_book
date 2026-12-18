"""
Tabular SARSA: the same agent as Q-learning, except for the update
and the order in which actions are chosen.
Usage:  python sarsa.py --env taxi
"""
from qlearn import QLearningAgent


class SarsaAgent(QLearningAgent):
  def update(self, s, a, r, s_next, a_next, terminated):
    future = 0.0 if terminated else self.Q[s_next, a_next]
    td_error = r + self.gamma * future - self.Q[s, a]
    self.Q[s, a] += self.alpha * td_error

  def train(self, n_episodes):
    returns = []
    state, _ = self.env.reset(seed=self.seed)
    for i in range(n_episodes):
      if i > 0:
        state, _ = self.env.reset()
      action = self.epsilon_greedy(state)
      total = 0.0
      while True:
        next_state, reward, terminated, truncated, _ = \
            self.env.step(action)
        next_action = self.epsilon_greedy(next_state)
        self.update(state, action, reward, next_state, next_action,
                    terminated)
        total += reward
        state, action = next_state, next_action
        if terminated or truncated:
          break
      returns.append(total)
      self.epsilon = max(self.epsilon * self.decay, self.eps_min)
    return returns


if __name__ == "__main__":
  import argparse
  from td_utils import make_env, run_episodes
  parser = argparse.ArgumentParser()
  parser.add_argument("--env", default="taxi", choices=["frozenlake", "taxi"])
  parser.add_argument("--episodes", type=int, default=20_000)
  args = parser.parse_args()
  env = make_env(args.env)
  agent = SarsaAgent(env)
  agent.train(args.episodes)
  print(run_episodes(env, agent.greedy, n_episodes=1000, seed=0))
