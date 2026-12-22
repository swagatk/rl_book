"""
Copy the code listings of latex/chap06.tex from the scripts in this folder,
so that the book always shows the code that runs.
test_listings.py checks that they match.

Usage (from this folder):  python update_listings.py
"""
import pathlib
import re

HERE = pathlib.Path(__file__).resolve().parent
TEX = HERE.parent / "latex" / "chap06.tex"

# listing label -> (script, first line of excerpt, text that follows it)
EXCERPTS = {
    "lst:policy_net": ("pg_utils.py", "def dense_network", None),
    "lst:returns": ("reinforce.py", "def discounted_returns", "\n\nclass"),
    "lst:pg_agent": ("reinforce.py", "class REINFORCEAgent",
                     "  @tf.function"),
    "lst:pg_mc": ("reinforce.py", "  @tf.function", "\n\ndef train_"),
    "lst:train_env": ("reinforce.py", "def train_reinforce", None),
    "lst:pg_cp": ("cp_reinforce.py", None, None),
    "lst:action_noise": ("ddpg.py", "class OUActionNoise", "\n\nclass Actor"),
    "lst:ddpg_actor": ("ddpg.py", "class Actor", "\n\nclass DDPGAgent"),
    "lst:ddpg": ("ddpg.py", "class DDPGAgent", "  @tf.function"),
    "lst:ddpg_update": ("ddpg.py", "  @tf.function", "\n\ndef train_"),
    "lst:ddpg_train_env": ("ddpg.py", "def train_ddpg", None),
    "lst:ddpg_main_pendu": ("pendu_ddpg.py", None, None),
    "lst:ppo_policy": ("ppo.py", "class GaussianPolicy", "\n\ndef gae"),
    "lst:gae": ("ppo.py", "def gae", "\n\nclass PPOAgent"),
    "lst:ppo_agent": ("ppo.py", "class PPOAgent", "  @tf.function"),
    "lst:ppo_actor": ("ppo.py", "  @tf.function", "  def train"),
    "lst:ppo_train_step": ("ppo.py", "  def train", "\n\ndef train_ppo"),
    "lst:ppo_train": ("ppo.py", "def train_ppo", None),
    "lst:ppo_pendu": ("pendu_ppo.py", None, None),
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
