"""
Double DQN on Atari Ms. Pac-Man.
Usage:  python atari_dqn.py --steps 100000     (a GPU helps)
"""
import keras


def conv_q_network(n_actions, obs_shape=(84, 84, 4)):
  L = keras.layers
  return keras.Sequential([
      L.Input(shape=obs_shape),
      L.Rescaling(1.0 / 255),            # pixel values to [0, 1]
      L.Conv2D(32, 8, strides=4, activation="relu"),
      L.Conv2D(64, 4, strides=2, activation="relu"),
      L.Conv2D(64, 3, strides=1, activation="relu"),
      L.Flatten(),
      L.Dense(512, activation="relu"),
      L.Dense(int(n_actions))])


# settings for a short run; the original DQN used 50 million steps
SETTINGS = dict(lr=1e-4, buffer_size=50_000, batch_size=32,
                train_start=5000, train_every=4, target_every=2000,
                eps_steps=50_000, eps_min=0.05)


def dueling_q_network(n_actions, obs_shape=(84, 84, 4)):
  """Dueling architecture: Q(s, a) = V(s) + A(s, a) - mean_a A(s, a)."""
  body = conv_q_network(n_actions, obs_shape)
  x = body.layers[-2].output             # the 512 features
  v = keras.layers.Dense(1)(x)
  adv = keras.layers.Dense(int(n_actions))(x)
  mean = keras.layers.Lambda(
      lambda z: keras.ops.mean(z, axis=1, keepdims=True),
      output_shape=(1,))(adv)
  q = keras.layers.Subtract()([keras.layers.Add()([v, adv]), mean])
  return keras.Model(body.inputs[0], q)



if __name__ == "__main__":
  import argparse
  from dqn_utils import evaluate, seed_everything
  from dqn import DQNAgent, train
  from wrappers import make_atari
  parser = argparse.ArgumentParser()
  parser.add_argument("--steps", type=int, default=100_000)
  parser.add_argument("--dueling", action="store_true")
  parser.add_argument("--seed", type=int, default=0)
  args = parser.parse_args()
  seed_everything(args.seed)
  env = make_atari()
  build = dueling_q_network if args.dueling else conv_q_network
  agent = DQNAgent(build(env.action_space.n), seed=args.seed, **SETTINGS)
  _, returns = train(env, agent, args.steps, seed=args.seed)
  print("training episodes:", len(returns), "last 10 scores:", returns[-10:])
  print("greedy policy, 10 episodes:", evaluate(
      make_atari(clip_reward=False), agent.greedy, 10)["mean_return"])
