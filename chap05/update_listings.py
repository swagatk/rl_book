"""
Copy the code listings of latex/chap05.tex from the scripts in this folder,
so that the book always shows the code that runs.
test_listings.py checks that they match.

Usage (from this folder):  python update_listings.py
"""
import pathlib
import re

HERE = pathlib.Path(__file__).resolve().parent
TEX = HERE.parent / "latex" / "chap05.tex"

# listing label -> (script, first line of excerpt, text that follows it)
EXCERPTS = {
    "lst:replay_buffer": ("buffer.py", "class ReplayBuffer", "  # used by"),
    "lst:unpack": ("buffer.py", "def unpack", "\n\nclass SumTree"),
    "lst:q_network": ("dqn.py", "def dense_q_network", "\n\nclass"),
    "lst:ddqn": ("dqn.py", "class DQNAgent:", "  @tf.function"),
    "lst:ddqn_exprep": ("dqn.py", "  @tf.function", "\n\nclass DQNPERAgent"),
    "lst:ddqn_train": ("dqn.py", "def train", None),
    "lst:dqn_cp_train": ("dqn_cp.py", None, None),
    "lst:st_class": ("buffer.py", "class SumTree", "\n\nclass Prioritised"),
    "lst:st_buffer": ("buffer.py", "class PrioritisedReplayBuffer", None),
    "lst:dqn_per": ("dqn.py", "class DQNPERAgent", "\n\ndef train"),
    "lst:shaping": ("mountain_car.py", "def energy", None),
    "lst:mc_dqn_per": ("mc_dqn.py", None, None),
    "lst:atari": ("wrappers.py", "gym.register_envs", None),
    "lst:dqn_atari": ("atari_dqn.py", "def conv_q_network",
                      "\n\ndef dueling"),
}

BLOCK = re.compile(r"(\\begin\{pygments\}\[[^\]]*\]\{python\}\n)(.*?)(\n\s*\\end\{pygments\}"
                   r".*?\\label\{(lst:[\w]+)\})", re.S)


def excerpt(script, start, stop):
  text = (HERE / script).read_text()
  i = text.index("\n" + start) + 1 if start else 0
  j = text.index(stop, i) if stop else len(text)
  return text[i:j].strip("\n").rstrip()


def update(tex):
  seen = []

  def fill(m):
    label = m.group(4)
    seen.append(label)
    return m.group(1) + excerpt(*EXCERPTS[label]) + m.group(3)
  new = BLOCK.sub(fill, tex)
  assert sorted(seen) == sorted(EXCERPTS), seen
  return new


if __name__ == "__main__":
  TEX.write_text(update(TEX.read_text()))
  print("Updated", TEX)
