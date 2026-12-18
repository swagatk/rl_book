"""
Copy the code listings of latex/chap03.tex from the scripts in this folder,
so that the book always shows the code that runs.
test_listings.py checks that they match.

Usage (from this folder):  python update_listings.py
"""
import pathlib
import re

HERE = pathlib.Path(__file__).resolve().parent
TEX = HERE.parent / "latex" / "chap03.tex"

# listing label -> (script, first line of excerpt, text that follows it)
EXCERPTS = {
    "lst:est_pi_code": ("estimate_pi.py", "rng = np.random", "\n\nplt.figure"),
    "lst:bj_env": ("blackjack_demo.py", "from mc_utils", None),
    "lst:mc_utils": ("mc_utils.py", "def generate_episode", "\n\ndef provenance"),
    "lst:mcp_fv": ("mc_prediction.py", "def sample_policy_probs", None),
    "lst:fvmcc_code": ("mc_control.py", "class MCControlAgent", None),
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
