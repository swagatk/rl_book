"""
Copy the code listings of latex/chap04.tex from the scripts in this folder,
so that the book always shows the code that runs.
test_listings.py checks that they match.

Usage (from this folder):  python update_listings.py
"""
import pathlib
import re

HERE = pathlib.Path(__file__).resolve().parent
TEX = HERE.parent / "latex" / "chap04.tex"

# listing label -> (script, first line of excerpt, text that follows it)
EXCERPTS = {
    "lst:qlearn": ("qlearn.py", "class QLearningAgent", "\n\nif __name__"),
    "lst:sarsa": ("sarsa.py", "class SarsaAgent", "\n\nif __name__"),
    "lst:flake_qlearn": ("frozenlake_demo.py", "from qlearn", None),
    "lst:taxi_qlearn": ("taxi_demo.py", "from qlearn", None),
}

BLOCK = re.compile(r"(\\begin\{pygments\}\[[^\]]*\]\{python\}\n)(.*?)(\n\s*\\end\{pygments\}"
                   r".*?\\label\{(lst:[\w]+)\})", re.S)


def excerpt(script, start, stop):
  text = (HERE / script).read_text()
  i = text.index(start)
  j = text.index(stop, i) if stop else len(text)
  return text[i:j].rstrip()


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
