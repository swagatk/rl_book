import keras
import numpy as np
import tensorflow as tf

reward = np.array([2.0, 1.0, 0.0, -1.0], np.float32)  # four answers
reference = np.array([0.1, 0.3, 0.4, 0.2], np.float32)
better = tf.sigmoid(reward[:, None] - reward[None])   # P(i beats j)
pairs = reference[:, None] * reference[None]      # how often we ask

for beta in [2.0, 1.0, 0.5]:
  best = reference * np.exp(reward / beta)        # the formula
  best /= best.sum()
  logits = tf.Variable(np.log(reference))         # DPO
  optimizer = keras.optimizers.Adam(0.05)
  for _ in range(500):
    with tf.GradientTape() as tape:
      logp = tf.nn.log_softmax(logits)
      implied = beta * (logp - np.log(reference))     # the reward
      margin = implied[:, None] - implied[None]
      loss = tf.reduce_sum(pairs * better * tf.nn.softplus(-margin))
    optimizer.apply([tape.gradient(loss, logits)], [logits])
  print(f"beta = {beta}: formula", best.round(3),
        " DPO", tf.nn.softmax(logits).numpy().round(3))
