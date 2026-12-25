"""
The first version of SAC: a value network V(s) and its target network
take the place of the two target critics.
"""
import keras
import tensorflow as tf

from sac import SACAgent
from sac_utils import dense_network


class SACValueAgent(SACAgent):
  def __init__(self, *args, lr=1e-3, **kwargs):
    super().__init__(*args, lr=lr, **kwargs)
    self.value_optimizer = keras.optimizers.Adam(lr)

  def create_targets(self, n_states, hidden):
    self.value, self.value_target = [
        dense_network(n_states, 1, hidden) for _ in range(2)]
    self.value_target.set_weights(self.value.get_weights())
    self.pairs = [(self.value, self.value_target)]

  def next_value(self, s_next, eps):
    return self.value_target(s_next)[:, 0]

  def update_value(self, s, value):
    # the target is the soft value of the SAME state s, with an
    # action of the current policy
    with tf.GradientTape() as tape:
      loss = tf.reduce_mean((value - self.value(s)[:, 0])**2)
    weights = self.value.trainable_variables
    self.value_optimizer.apply_gradients(
        zip(tape.gradient(loss, weights), weights))
