"""
Copy the code listings of latex/chap11.tex from the scripts in this folder,
so that the book always shows the code that runs.
test_listings.py checks that they match.

Usage (from this folder):  python update_listings.py
"""
import pathlib
import re

HERE = pathlib.Path(__file__).resolve().parent
TEX = HERE.parent / "latex" / "chap11.tex"

# listing label -> (script, first line of excerpt, text that follows it)
EXCERPTS = {
    "lst:dp_schedule": ("diffusion.py", "def cosine_schedule",
                        "\n\nclass Denoiser"),
    "lst:dp_net": ("diffusion.py", "class Denoiser",
                   "\n\nclass DiffusionAgent"),
    "lst:dp_data": ("diffusion.py", "  def set_data", "  def fit"),
    "lst:dp_update": ("diffusion.py", "  def fit", "  def set_sampler"),
    "lst:dp_sample": ("diffusion.py", "  def set_sampler",
                      "\n\nclass RecedingRunner"),
    "lst:dp_runner": ("diffusion.py", "class RecedingRunner", None),
    "lst:obstacle_expert": ("obstacle.py", "class ObstacleExpert", None),
    "lst:obstacle_dp": ("obstacle_dp.py", None, None),
    "lst:pick_dp": ("pick_dp.py", None, None),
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
