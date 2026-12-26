"""
Copy the code listings of latex/chap10.tex from the scripts in this folder,
so that the book always shows the code that runs.
test_listings.py checks that they match.

Usage (from this folder):  python update_listings.py
"""
import pathlib
import re

HERE = pathlib.Path(__file__).resolve().parent
TEX = HERE.parent / "latex" / "chap10.tex"

# listing label -> (script, first line of excerpt, text that follows it)
EXCERPTS = {
    "lst:attention": ("act.py", "class Attention", "\n\nclass Block"),
    "lst:block": ("act.py", "class Block", "\n\nclass ACT("),
    "lst:act": ("act.py", "class ACT(", "\n\nclass ACTAgent"),
    "lst:act_data": ("act.py", "  def set_data", "  def fit"),
    "lst:act_update": ("act.py", "  def update", "  @tf.function"),
    "lst:runner": ("act.py", "class Runner", None),
    "lst:collect": ("experts.py", "def collect", "\n\ndef evaluate"),
    "lst:lander_act": ("lander_act.py", None, None),
    "lst:pick_expert": ("experts.py", "class PickExpert",
                        "\n\nclass MemorylessExpert"),
    "lst:pick_act": ("pick_act.py", None, None),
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
