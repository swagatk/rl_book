"""
Copy the code listings of latex/chap12.tex from the scripts in this folder,
so that the book always shows the code that runs.
test_listings.py checks that they match.

Usage (from this folder):  python update_listings.py
"""
import pathlib
import re

HERE = pathlib.Path(__file__).resolve().parent
TEX = HERE.parent / "latex" / "chap12.tex"

# listing label -> (script, first line of excerpt, text that follows it)
EXCERPTS = {
    "lst:dpo_exact": ("dpo_exact.py", None, None),
    "lst:rlhf_human": ("balance.py", "def true_return", "\n\ndef ask"),
    "lst:rlhf_rm": ("rlhf.py", "def preference_loss",
                    "\n\ndef advantages"),
    "lst:rlhf_ppo": ("rlhf.py", "def ppo(", "\n\ndef ppo_update"),
    "lst:rlhf_dpo": ("rlhf.py", "def dpo_loss", None),
    "lst:cartpole_rlhf": ("cartpole_rlhf.py", None, None),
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
