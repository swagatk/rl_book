"""
Copy the code listings of latex/chap07.tex from the scripts in this folder,
so that the book always shows the code that runs.
test_listings.py checks that they match.

Usage (from this folder):  python update_listings.py
"""
import pathlib
import re

HERE = pathlib.Path(__file__).resolve().parent
TEX = HERE.parent / "latex" / "chap07.tex"

# listing label -> (script, first line of excerpt, text that follows it)
EXCERPTS = {
    "lst:nac_agent": ("actor_critic.py", "class ACAgent",
                      "  @tf.function"),
    "lst:nac_update": ("actor_critic.py", "  @tf.function",
                       "\n\ndef train_"),
    "lst:nac_train": ("actor_critic.py", "def train_actor_critic", None),
    "lst:nac_cp": ("cp_ac.py", None, None),
    "lst:a2c_returns": ("a2c.py", "def n_step_returns", "\n\nclass"),
    "lst:a2c_agent": ("a2c.py", "class A2CAgent", "  @tf.function"),
    "lst:a2c_grad": ("a2c.py", "  @tf.function", "\n\nclass Runner"),
    "lst:a2c_runner": ("a2c.py", "class Runner", "\n\ndef train_"),
    "lst:a2c_train": ("a2c.py", "def train_a2c", None),
    "lst:a2c_ll": ("ll_a2c.py", None, None),
    "lst:a3c_shared": ("a3c.py", "class SharedWeights", "\n\ndef worker"),
    "lst:a3c_worker": ("a3c.py", "def worker", "\n\ndef check_"),
    "lst:a3c_train": ("a3c.py", "def check_workers", None),
    "lst:a3c_ll": ("ll_a3c.py", None, None),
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
