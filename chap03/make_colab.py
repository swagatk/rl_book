"""
Write chap03_colab.ipynb: a self-contained Google Colab notebook that
recreates the Chapter 3 scripts, runs the tests and experiments, and
checks the printed outputs against the ones in the book. It needs no GPU.

Usage (from this folder):  python make_colab.py
"""
import json
import pathlib

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parent
SCRIPTS = ["mc_utils.py", "blackjack_exact.py", "estimate_pi.py", "blackjack_demo.py",
           "mc_prediction.py", "mc_control.py", "plot_blackjack.py", "draw_states.py",
           "run_experiments.py", "make_table.py", "make_figures.py", "test_mc.py"]
OUTPUTS = ["chap03_pi.out", "chap03_blackjack.out", "chap03_prediction.out", "chap03_control.out"]


def md(text):
  return {"cell_type": "markdown", "metadata": {}, "source": text.strip("\n").splitlines(True)}


def code(text):
  return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
          "source": text.strip("\n").splitlines(True)}


def notebook():
  cells = [md("""
# Chapter 3: Monte Carlo methods

This notebook reproduces every result in Chapter 3 of the free edition of the book.
It recreates the scripts from `chap03/`, runs the tests, runs Monte Carlo prediction
and control on Blackjack (control with five seeds), checks the results against exact
values computed by dynamic programming, draws the figures, and checks that the printed
outputs match the ones in the book.

**Runtime:** CPU is enough (*Runtime → Change runtime type → CPU*). Running all
cells (*Runtime → Run all*): the experiments alone took about 8 minutes on a laptop CPU; the free tier of
Colab may be slower. The last cell downloads `chap03_results.zip`.
"""),
           code("""
%pip install -q "gymnasium>=1.3" pytest matplotlib
import gymnasium, numpy, sys, platform
print("python", sys.version.split()[0], "| gymnasium", gymnasium.__version__,
      "| numpy", numpy.__version__, "|", platform.platform())
"""),
           code("""
import os
for d in ["chap03/results", "latex/tables", "latex/outputs", "latex/figures/chap03", "expected"]:
  os.makedirs(f"/content/rl_book/{d}", exist_ok=True)
%cd /content/rl_book/chap03
""")]
  cells.append(md("## The Chapter 3 scripts"))
  for name in SCRIPTS:
    cells.append(code(f"%%writefile {name}\n" + (HERE / name).read_text()))
  cells.append(code("%%writefile pytest.ini\n" + (ROOT / "pytest.ini").read_text()))
  cells.append(md("## Printed outputs in the book, for comparison"))
  for name in OUTPUTS:
    text = (ROOT / "latex" / "outputs" / name).read_text()
    cells.append(code(f"%%writefile ../expected/{name}\n" + text))
  cells += [
      md("## Tests (the slow ones are skipped)"),
      code('!python -m pytest test_mc.py -q -p no:cacheprovider -m "not slow"'),
      md("## Experiments, table and figures"),
      code("!python run_experiments.py && python make_table.py && python make_figures.py"
           " && cat ../latex/tables/chap03_*.tex"),
      md("## Programs shown in the book, compared with the book's output"),
      code("""
import subprocess, difflib
for demo, out in [("estimate_pi.py", "chap03_pi.out"), ("blackjack_demo.py", "chap03_blackjack.out"),
                  ("mc_prediction.py", "chap03_prediction.out"), ("mc_control.py", "chap03_control.out")]:
  fresh = subprocess.run([sys.executable, demo], capture_output=True, text=True,
                         check=True, env=dict(os.environ, MPLBACKEND="Agg")).stdout
  open(f"../latex/outputs/{out}", "w").write(fresh)
  expected = open(f"../expected/{out}").read()
  same = fresh.rstrip() == expected.rstrip()   # Colab may drop the final newline
  print(f"=== {demo}:", "MATCHES the book" if same else "DIFFERS from the book")
  print(fresh)
  if not same:
    print("".join(difflib.unified_diff(expected.splitlines(True), fresh.splitlines(True),
                                       "book", "this run")))
"""),
      md("## Download the results"),
      code("""
!cd /content/rl_book && pip freeze > chap03/results/pip_freeze.txt && zip -qr /content/chap03_results.zip chap03/results latex/tables latex/outputs latex/figures/chap03
from google.colab import files
files.download("/content/chap03_results.zip")
"""),
  ]
  return {"cells": cells, "metadata": {"colab": {"provenance": []},
                                       "kernelspec": {"display_name": "Python 3", "name": "python3"},
                                       "language_info": {"name": "python"}},
          "nbformat": 4, "nbformat_minor": 0}


if __name__ == "__main__":
  out = HERE / "chap03_colab.ipynb"
  out.write_text(json.dumps(notebook(), indent=1) + "\n")
  print("Wrote", out)
