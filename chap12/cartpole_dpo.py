import os
from typing import Any

import gymnasium as gym
import numpy as np
import wandb

# Hide TensorFlow diagnostic logs before importing TF.
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
import tensorflow as tf


# ==============================================================================
# 1. DISCRETE POLICY NETWORK
# ==============================================================================
class DiscretePolicy(tf.keras.Model):
    """
    A simple MLP policy for discrete action spaces that outputs action logits.
    """

    def __init__(self, num_actions: int, hidden_dim: int = 64):
        super().__init__()
        self.net = tf.keras.Sequential(
            [
                tf.keras.layers.Dense(hidden_dim, activation="relu"),
                tf.keras.layers.Dense(hidden_dim, activation="relu"),
                tf.keras.layers.Dense(num_actions),
            ]
        )

    def call(self, state: tf.Tensor) -> tf.Tensor:
        return self.net(state)

    def get_action(self, state: tf.Tensor) -> int:
        """Sample an action from the categorical distribution over logits."""
        logits = self(state)
        action = tf.random.categorical(logits, num_samples=1)
        return int(action[0, 0])


# ==============================================================================
# 2. MOCK PREFERENCE DATASET GENERATOR
# ==============================================================================
def generate_cartpole_preferences(num_samples: int = 2000):
    """
    Simulate a synthetic preference dataset for CartPole.

    CartPole state: [cart_position, cart_velocity, pole_angle, pole_velocity]
    Actions: 0 (left), 1 (right)
    """
    print("Generating synthetic 'Human Preference' data for CartPole...")

    positions = np.random.uniform(-2.4, 2.4, num_samples)
    velocities = np.random.uniform(-1.0, 1.0, num_samples)
    angles = np.random.uniform(-0.2, 0.2, num_samples)
    angular_vels = np.random.uniform(-1.0, 1.0, num_samples)

    states = np.stack([positions, velocities, angles, angular_vels], axis=1).astype(
        np.float32
    )

    a_win = []
    a_lose = []

    for state in states:
        angle = state[2]
        angular_vel = state[3]

        # Heuristic preference: move in the direction of current fall momentum.
        if angle + 0.1 * angular_vel > 0:
            preferred_action = 1
            rejected_action = 0
        else:
            preferred_action = 0
            rejected_action = 1

        a_win.append(preferred_action)
        a_lose.append(rejected_action)

    return (
        tf.constant(states),
        tf.constant(a_win, dtype=tf.int32),
        tf.constant(a_lose, dtype=tf.int32),
    )


# ==============================================================================
# 3. DIRECT PREFERENCE OPTIMIZATION (DPO) LOSS
# ==============================================================================
def get_action_log_probs(logits: tf.Tensor, actions: tf.Tensor) -> tf.Tensor:
    """Return log-probabilities corresponding to the provided discrete actions."""
    log_probs_all = tf.nn.log_softmax(logits, axis=-1)

    batch_size = tf.shape(actions)[0]
    indices = tf.stack([tf.range(batch_size), actions], axis=1)
    return tf.gather_nd(log_probs_all, indices)


def compute_discrete_dpo_loss(
    pi_theta: Any,
    pi_ref: Any,
    states: tf.Tensor,
    a_win: tf.Tensor,
    a_lose: tf.Tensor,
    beta: float = 0.1,
):
    """Compute DPO loss for discrete actions."""
    logits_ref = pi_ref(states)
    log_prob_ref_w = get_action_log_probs(logits_ref, a_win)
    log_prob_ref_l = get_action_log_probs(logits_ref, a_lose)

    logits_theta = pi_theta(states)
    log_prob_w = get_action_log_probs(logits_theta, a_win)
    log_prob_l = get_action_log_probs(logits_theta, a_lose)

    implicit_reward_win = beta * (log_prob_w - log_prob_ref_w)
    implicit_reward_lose = beta * (log_prob_l - log_prob_ref_l)

    logits = implicit_reward_win - implicit_reward_lose
    # Numerically stable equivalent of -log(sigmoid(logits)).
    loss = tf.reduce_mean(tf.nn.softplus(-logits))

    reward_margin = tf.reduce_mean(implicit_reward_win - implicit_reward_lose)
    return loss, reward_margin


# ==============================================================================
# 4. TRAINING AND EVALUATION LOOP
# ==============================================================================
def evaluate_policy(env, model: Any, episodes: int = 3) -> float:
    """Run the policy in the environment and return mean episode length."""
    total_rewards = []
    for _ in range(episodes):
        state, _ = env.reset()
        done = False
        episode_return = 0.0
        while not done:
            state_tensor = tf.convert_to_tensor([state], dtype=tf.float32)
            action = model.get_action(state_tensor)
            state, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            episode_return += float(reward)
        total_rewards.append(episode_return)
    return float(np.mean(total_rewards))


def main():
    env = gym.make("CartPole-v1")
    if not isinstance(env.action_space, gym.spaces.Discrete):
        raise TypeError("CartPole-v1 is expected to have a discrete action space")
    num_actions = int(env.action_space.n)

    batch_size = 64
    epochs = 30
    beta = 0.5
    eval_episodes = 10

    run = wandb.init(
        project="rl-book-cartpole-dpo",
        name="cartpole-dpo",
        config={
            "env_name": "CartPole-v1",
            "batch_size": batch_size,
            "epochs": epochs,
            "beta": beta,
            "learning_rate": 1e-3,
            "num_samples": 2500,
            "eval_episodes": eval_episodes,
        },
    )

    states, a_win, a_lose = generate_cartpole_preferences(num_samples=2500)
    dataset = tf.data.Dataset.from_tensor_slices((states, a_win, a_lose))
    dataset = dataset.shuffle(2500).batch(batch_size)

    print("\nInitializing Policies...")
    pi_ref = DiscretePolicy(num_actions=num_actions)
    pi_theta = DiscretePolicy(num_actions=num_actions)

    dummy_state = tf.zeros((1, 4), dtype=tf.float32)
    pi_ref(dummy_state)
    pi_theta(dummy_state)
    pi_theta.set_weights(pi_ref.get_weights())

    optimizer = tf.keras.optimizers.Adam(learning_rate=1e-3)

    print("\nEvaluating Reference Policy (Before DPO)...")
    pre_train_reward = evaluate_policy(env, pi_ref, episodes=eval_episodes)
    print(f"Average Survival Steps (Pre-Training): {pre_train_reward:.1f} steps")
    wandb.log(
        {
            "eval/pre_train_reward": pre_train_reward,
            "eval/phase": 0,
        }
    )

    print("\nBeginning Direct Preference Optimization (DPO)...")
    for epoch in range(1, epochs + 1):
        epoch_loss = 0.0
        epoch_margin = 0.0
        steps = 0

        for batch_states, batch_win, batch_lose in dataset:
            with tf.GradientTape() as tape:
                loss, margin = compute_discrete_dpo_loss(
                    pi_theta,
                    pi_ref,
                    batch_states,
                    batch_win,
                    batch_lose,
                    beta=beta,
                )

            grads = tape.gradient(loss, pi_theta.trainable_variables)
            optimizer.apply_gradients(zip(grads, pi_theta.trainable_variables))

            epoch_loss += float(loss.numpy())
            epoch_margin += float(margin.numpy())
            steps += 1

        avg_loss = epoch_loss / steps
        avg_margin = epoch_margin / steps

        wandb.log(
            {
                "train/epoch": epoch,
                "train/dpo_loss": avg_loss,
                "train/implicit_reward_margin": avg_margin,
            },
            step=epoch,
        )

        if epoch % 3 == 0 or epoch == 1:
            print(
                f"Epoch {epoch:02d}/{epochs} | "
                f"DPO Loss: {avg_loss:.4f} | "
                f"Implicit Reward Margin (Win - Lose): {avg_margin:.4f}"
            )

    print("\nEvaluating Active Policy (After DPO)...")
    post_train_reward = evaluate_policy(env, pi_theta, episodes=eval_episodes)
    print(f"Average Survival Steps (Post-Training): {post_train_reward:.1f} steps")

    wandb.log(
        {
            "eval/post_train_reward": post_train_reward,
            "eval/reward_improvement": post_train_reward - pre_train_reward,
            "eval/phase": 1,
        },
        step=epochs + 1,
    )

    if run is not None:
        run.summary["pre_train_reward"] = pre_train_reward
        run.summary["post_train_reward"] = post_train_reward
        run.summary["reward_improvement"] = post_train_reward - pre_train_reward
        wandb.finish()

    env.close()


if __name__ == "__main__":
    main()