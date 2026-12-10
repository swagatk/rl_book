"""
Write chap02_colab.ipynb: a self-contained Google Colab notebook that
recreates the Chapter 2 scripts, runs the tests and experiments, and checks
the printed outputs against the ones in the book. It needs no GPU.

Usage (from this folder):  python make_colab.py
"""
import json
import pathlib

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parent
SCRIPTS = ["dp_utils.py", "value_iteration.py", "policy_iteration_1.py",
           "policy_iteration_2.py", "policy_iteration_3.py", "frozenlake_demo.py",
           "taxi_demo.py", "run_experiments.py", "make_table.py", "test_dp.py"]
OUTPUTS = ["chap02_frozenlake.out", "chap02_taxi.out"]


def md(text):
  return {"cell_type": "markdown", "metadata": {}, "source": text.strip("\n").splitlines(True)}


def code(text):
  return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
          "source": text.strip("\n").splitlines(True)}


def notebook():
  cells = [md("""
# Chapter 2: Markov decision processes and dynamic programming

This notebook reproduces every result in Chapter 2 of the free edition of the book.
It recreates the scripts from `chap02/`, runs the tests, evaluates value iteration
and the three versions of policy iteration on Frozen Lake and Taxi (1000 seeded
episodes each), and checks that the printed outputs match the ones in the book.

**Runtime:** CPU is enough (*Runtime → Change runtime type → CPU*). Running all
cells (*Runtime → Run all*) takes a few minutes on the free tier. The last cell
downloads `chap02_results.zip`.
"""),
           code("""
%pip install -q "gymnasium>=1.3" pytest
import gymnasium, numpy, sys, platform
print("python", sys.version.split()[0], "| gymnasium", gymnasium.__version__,
      "| numpy", numpy.__version__, "|", platform.platform())
"""),
           code("""
import os
os.makedirs("/content/rl_book/chap02/results", exist_ok=True)
os.makedirs("/content/rl_book/latex/tables", exist_ok=True)
os.makedirs("/content/rl_book/latex/outputs", exist_ok=True)
os.makedirs("/content/rl_book/expected", exist_ok=True)
%cd /content/rl_book/chap02
""")]
  cells.append(md("## The Chapter 2 scripts"))
  for name in SCRIPTS:
    cells.append(code(f"%%writefile {name}\n" + (HERE / name).read_text()))
  cells.append(code("%%writefile pytest.ini\n" + (ROOT / "pytest.ini").read_text()))
  cells.append(md("## Printed outputs in the book, for comparison"))
  for name in OUTPUTS:
    text = (ROOT / "latex" / "outputs" / name).read_text()
    cells.append(code(f"%%writefile ../expected/{name}\n" + text))
  cells += [
      md("## Tests"),
      code('!python -m pytest test_dp.py -q -p no:cacheprovider'),
      md("## Experiments and table (all methods, both environments)"),
      code("!python run_experiments.py && python make_table.py && cat ../latex/tables/chap02_dp.tex"),
      md("## Programs shown in the book, compared with the book's output"),
      code("""
import subprocess, difflib
for demo, out in [("frozenlake_demo.py", "chap02_frozenlake.out"),
                  ("taxi_demo.py", "chap02_taxi.out")]:
  fresh = subprocess.run([sys.executable, demo], capture_output=True, text=True,
                         check=True).stdout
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
!cd /content/rl_book && pip freeze > chap02/results/pip_freeze.txt && zip -qr /content/chap02_results.zip chap02/results latex/tables latex/outputs
from google.colab import files
files.download("/content/chap02_results.zip")
"""),
  ]
  return {"cells": cells, "metadata": {"colab": {"provenance": []},
                                       "kernelspec": {"display_name": "Python 3", "name": "python3"},
                                       "language_info": {"name": "python"}},
          "nbformat": 4, "nbformat_minor": 0}


if __name__ == "__main__":
  out = HERE / "chap02_colab.ipynb"
  out.write_text(json.dumps(notebook(), indent=1) + "\n")
  print("Wrote", out)
