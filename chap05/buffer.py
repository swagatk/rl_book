"""
Replay buffers: uniform sampling (ReplayBuffer) and sampling in
proportion to priorities (PrioritisedReplayBuffer, built on SumTree).
"""
import numpy as np


class ReplayBuffer:
  def __init__(self, capacity, seed=None):
    self.capacity = capacity
    self.buffer = np.empty(capacity, dtype=object)
    self.idx = 0            # where the next experience is stored
    self.full = False
    self.rng = np.random.default_rng(seed)

  def add(self, experience):
    self.buffer[self.idx] = experience
    self.idx = (self.idx + 1) % self.capacity
    self.full = self.full or self.idx == 0

  def sample(self, batch_size=24):
    indices = self.rng.integers(len(self), size=batch_size)
    return self.buffer[indices]

  def __len__(self):
    return self.capacity if self.full else self.idx

  def __getitem__(self, index):
    if not 0 <= index < len(self):
      raise IndexError("index out of range")
    return self.buffer[index]

  # used by the soft actor-critic agents of Chapter 8
  def sample_unpacked(self, obs_shape, action_shape, batch_size=24):
    """Return a batch as arrays: states, actions, rewards, next_states,
    dones; rewards and dones have shape (batch_size, 1)."""
    s, a, r, s_next, d = unpack(self.sample(batch_size))
    return (s.reshape(batch_size, *obs_shape),
            a.reshape(batch_size, *action_shape), r.reshape(-1, 1),
            s_next.reshape(batch_size, *obs_shape), d.reshape(-1, 1))


def unpack(batch):
  """Turn a batch of (s, a, r, s', terminated) tuples into arrays."""
  s, a, r, s_next, terminated = zip(*batch)
  return (np.stack(s), np.array(a), np.array(r, dtype=np.float32),
          np.stack(s_next), np.array(terminated, dtype=np.float32))


class SumTree:
  def __init__(self, capacity):
    self.capacity = capacity                 # n, the number of leaves
    self.tree = np.zeros(2 * capacity - 1)   # priorities and sums
    self.data = np.empty(capacity, dtype=object)
    self.pointer = 0             # where the next experience is stored
    self.full = False

  def add(self, priority, experience):
    self.data[self.pointer] = experience
    self.update(self.pointer + self.capacity - 1, priority)
    self.pointer = (self.pointer + 1) % self.capacity
    self.full = self.full or self.pointer == 0

  def update(self, tree_index, priority):
    self.tree[tree_index] = priority
    while tree_index > 0:        # recompute the sums up to the root
      tree_index = (tree_index - 1) // 2
      left = 2 * tree_index + 1
      self.tree[tree_index] = self.tree[left] + self.tree[left + 1]

  def get_leaf(self, v):
    """Find the leaf whose segment of the line contains v."""
    i = 0
    while i < self.capacity - 1:             # until i is a leaf
      left, right = 2 * i + 1, 2 * i + 2
      if v < self.tree[left] or self.tree[right] == 0:
        i = left
      else:
        v -= self.tree[left]
        i = right
    return i, self.tree[i], self.data[i - self.capacity + 1]

  @property
  def total_priority(self):
    return self.tree[0]

  def __len__(self):
    return self.capacity if self.full else self.pointer


class PrioritisedReplayBuffer:
  def __init__(self, capacity, a=0.6, b=0.4, b_steps=50_000, e=0.01,
               seed=None):
    self.tree = SumTree(capacity)
    self.a, self.b, self.e = a, b, e
    self.b_increment = (1.0 - b) / b_steps   # b reaches 1 at the end
    self.max_priority = 1.0
    self.rng = np.random.default_rng(seed)

  def add(self, experience):
    # new experiences get the highest priority seen so far, so that
    # each one is likely to be replayed soon
    self.tree.add(self.max_priority, experience)

  def sample(self, batch_size):
    """Return leaf indices, experiences and importance weights."""
    segment = self.tree.total_priority / batch_size
    values = segment * (np.arange(batch_size)
                        + self.rng.random(batch_size))
    leaves = [self.tree.get_leaf(v) for v in values]
    indices, priorities, batch = zip(*leaves)
    p = np.array(priorities) / self.tree.total_priority
    weights = (len(self) * p) ** (-self.b)
    self.b = min(1.0, self.b + self.b_increment)
    weights = (weights / weights.max()).astype(np.float32)
    return indices, batch, weights

  def update_priorities(self, indices, td_errors):
    priorities = (np.abs(td_errors) + self.e) ** self.a
    self.max_priority = max(self.max_priority, priorities.max())
    for i, p in zip(indices, priorities):
      self.tree.update(i, p)

  def __len__(self):
    return len(self.tree)
