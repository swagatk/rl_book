"""
Asynchronous advantage actor-critic (A3C). Each worker is a process
with its own environment and its own copy of the networks. The workers
change the shared weights whenever they have a gradient, without
waiting for each other.
"""
import multiprocessing as mp
import queue
import time

import gymnasium as gym
import numpy as np


class SharedWeights:
  """The global weights and the state of the Adam optimiser, as
  vectors in memory that all the processes can read and write.
  `rates` has the learning rate of each array in `weights`; they fall
  linearly to 0 during n_steps environment steps."""
  def __init__(self, context, weights, rates, n_steps, b1=0.9,
               b2=0.999, eps=1e-7):
    self.shapes = [w.shape for w in weights]
    size = sum(w.size for w in weights)
    self.buffers = [context.RawArray("f", size) for _ in range(3)]
    self.lock = context.Lock()
    self.updates = context.RawValue("q", 0)    # number of updates
    self.steps = context.RawValue("q", 0)      # environment steps
    self.n_steps = n_steps
    self.b1, self.b2, self.eps = b1, b2, eps
    self.rates = np.concatenate([np.full(w.size, rate, np.float32)
                                 for w, rate in zip(weights, rates)])
    self.vector(0)[:] = np.concatenate([w.ravel() for w in weights])

  def vector(self, i):    # 0: weights; 1, 2: gradient averages
    return np.frombuffer(self.buffers[i], dtype=np.float32)

  def read(self):
    """A copy of the weights, and the number of updates so far."""
    with self.lock:
      flat, updates = self.vector(0).copy(), self.updates.value
    ends = np.cumsum([int(np.prod(shape)) for shape in self.shapes])
    return [part.reshape(shape) for part, shape in
            zip(np.split(flat, ends[:-1]), self.shapes)], updates

  def apply(self, grads, n_steps):
    """One Adam step with a gradient that was computed from n_steps
    steps. Returns the numbers of steps and updates before it."""
    g = np.concatenate([np.asarray(x).ravel() for x in grads])
    with self.lock:
      w, m, v = [self.vector(i) for i in range(3)]
      steps, updates = self.steps.value, self.updates.value
      self.steps.value += n_steps
      self.updates.value += 1
      m += (1 - self.b1) * (g - m)
      v += (1 - self.b2) * (g**2 - v)
      k = updates + 1
      scale = max(0.0, 1 - steps / self.n_steps)
      scale *= np.sqrt(1 - self.b2**k) / (1 - self.b1**k)
      step = self.rates * m / (np.sqrt(v) + self.eps)
      w -= np.float32(scale) * step
    return steps, updates


def worker(index, shared, results, start, env_name, agent_args,
           horizon, seed):
  import tensorflow as tf
  tf.config.threading.set_intra_op_parallelism_threads(1)
  tf.config.threading.set_inter_op_parallelism_threads(1)
  from a2c import A2CAgent, Runner
  agent = A2CAgent(**agent_args, seed=1000 * seed + index)
  runner = Runner([gym.make(env_name)], seed=1000 * seed + index)
  batch, _ = runner.collect(agent, horizon)  # compiles the functions
  agent.gradients_from(batch)
  runner = Runner(runner.envs, seed=1000 * seed + index)
  episodes, delays = [], []
  start.wait()                     # begin together with the others
  while shared.steps.value < shared.n_steps:
    weights, read_at = shared.read()       # 1. copy the weights
    for variable, value in zip(agent.weights, weights):
      variable.assign(value)
    batch, finished = runner.collect(agent, horizon)          # 2.
    grads = agent.gradients_from(batch)                       # 3.
    step, updates = shared.apply(grads, horizon)              # 4.
    delays.append(updates - read_at)   # updates made by the others
    episodes += [(step + t, score) for t, score in finished]
  results.put((episodes, delays))


def check_workers(processes):
  if any(p.exitcode for p in processes):     # None: still running
    raise RuntimeError("a worker process has crashed")


def train_a3c(env_name, agent_args, n_steps, n_workers=4, horizon=32,
              seed=0):
  """Train with n_workers processes. Returns the trained agent, the
  step at which each episode ended, its return, and statistics."""
  from a2c import A2CAgent
  agent = A2CAgent(**agent_args, seed=seed)
  n_actor = len(agent.actor.trainable_variables)
  rates = [agent.lr if i < n_actor else agent.lr_critic
           for i in range(len(agent.weights))]
  context = mp.get_context("spawn")
  shared = SharedWeights(context, [w.numpy() for w in agent.weights],
                         rates, n_steps)
  results, start = context.Queue(), context.Barrier(n_workers + 1)
  processes = [context.Process(
      target=worker, daemon=True,
      args=(i, shared, results, start, env_name, agent_args, horizon,
            seed)) for i in range(n_workers)]
  for p in processes:
    p.start()
  while start.n_waiting < n_workers:         # they are getting ready
    check_workers(processes)
    time.sleep(0.1)
  start.wait()
  began = time.perf_counter()
  output = []
  while len(output) < n_workers:
    try:
      output.append(results.get(timeout=5))
    except queue.Empty:                      # still training
      check_workers(processes)
  seconds = time.perf_counter() - began
  for p in processes:
    p.join()
  for variable, value in zip(agent.weights, shared.read()[0]):
    variable.assign(value)
  episodes = sorted(e for episodes, _ in output for e in episodes)
  delays = np.concatenate([d for _, d in output])
  info = dict(seconds=seconds, updates=shared.updates.value,
              steps=shared.steps.value,
              mean_delay=float(delays.mean()),
              max_delay=int(delays.max()))
  end_steps, scores = [[e[i] for e in episodes] for i in range(2)]
  return agent, end_steps, scores, info
