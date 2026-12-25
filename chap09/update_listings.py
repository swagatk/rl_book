"""
Copy the code listings of latex/chap09.tex from the scripts in this folder,
so that the book always shows the code that runs.
test_listings.py checks that they match.

Usage (from this folder):  python update_listings.py
"""
import pathlib
import re

HERE = pathlib.Path(__file__).resolve().parent
TEX = HERE.parent / "latex" / "chap09.tex"

# listing label -> (script, first line of excerpt, text that follows it)
EXCERPTS = {
    "lst:dynaq": ("dynaq.py", "class DynaQAgent",
                  "\n\nclass SamplingDynaQAgent"),
    "lst:taxi_dynaq": ("taxi_dynaq.py", None, None),
    "lst:dynaq_sampling": ("dynaq.py", "class SamplingDynaQAgent", None),
    "lst:ensemble": ("dynamics.py", "class EnsembleModel", None),
    "lst:planner": ("planner.py", "class PlanningAgent",
                    "\n\ndef train_planner"),
    "lst:pendu_plan": ("pendu_plan.py", None, None),
    "lst:gaussian": ("rssm.py", "class Gaussian", "\n\nclass Categorical"),
    "lst:world_model": ("rssm.py", "class WorldModel",
                        "  def sequence_loss"),
    "lst:world_loss": ("rssm.py", "  def sequence_loss", None),
    "lst:dreamer_agent": ("dreamer.py", "class DreamerAgent",
                          "  def learn(self)"),
    "lst:dreamer_update": ("dreamer.py", "  def apply(self",
                           "\n\ndef train_dreamer"),
    "lst:pendu_dreamer": ("pendu_dreamer.py", None, None),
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
