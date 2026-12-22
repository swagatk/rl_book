"""
Dueling Double DQN (D3QN) on Atari Ms. Pac-Man: the same as
    python atari_dqn.py --dueling
"""
import runpy
import sys

if __name__ == "__main__":
  sys.argv.append("--dueling")
  runpy.run_module("atari_dqn", run_name="__main__")
