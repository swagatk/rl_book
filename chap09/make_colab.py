"""
Write chap09_colab.ipynb: a self-contained Google Colab notebook that
recreates the Chapter 9 scripts, runs the tests, the programs shown in
the book and the experiments, and compares the results with the book.
It is meant for a free Colab account.

Usage (from this folder):  python make_colab.py
"""
import json
import pathlib

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parent
SCRIPTS = ["chap04/qlearn.py", "chap04/td_utils.py", "chap05/dqn_utils.py", "chap05/buffer.py",
           "chap06/pg_utils.py", "chap06/ddpg.py", "chap08/sac_utils.py", "chap08/sac.py"] + [
               "chap09/" + s for s in [
                   "mb_utils.py", "dynaq.py", "taxi_dynaq.py", "dynamics.py", "planner.py",
                   "pendu_plan.py", "rssm.py", "dreamer.py", "pendu_dreamer.py", "settings.py",
                   "run_experiments.py", "make_table.py", "make_figures.py", "test_mbrl.py"]]
DEMOS = [("taxi_dynaq.py", "chap09_taxi.out"), ("pendu_plan.py", "chap09_plan.out"),
         ("pendu_dreamer.py", "chap09_dreamer.out")]


def md(text):
  return {"cell_type": "markdown", "metadata": {}, "source": text.strip("\n").splitlines(True)}


def code(text):
  return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
          "source": text.strip("\n").splitlines(True)}


TIME = """**Time:** the experiments took about 47 minutes on a free Colab CPU machine with the settings
below. The tests and the three programs from the book, which run before them, add several minutes.
For a shorter run, set `DEEP_SEEDS = 1`."""


def book_summary():
  """Mean, lowest and highest return over the seeds in the book's results."""
  runs = json.loads((HERE / "results" / "mbrl_results.json").read_text())["runs"]
  groups = {}
  for r in runs:
    if r["experiment"] == "search":     # not part of the notebook
      continue
    groups.setdefault(f"{r['experiment']} | {r['method']}", []).append(r["mean_return"])
  return {k: [round(sum(v) / len(v), 2), round(min(v), 2), round(max(v), 2), len(v)]
          for k, v in sorted(groups.items())}


def notebook():
  cells = [md("""
# Chapter 9: Model-based reinforcement learning

This notebook reproduces the results in Chapter 9 of the free edition of the book: Dyna-Q on
Taxi and Frozen Lake, planning with a learned model on Pendulum, and a small Dreamer on
Pendulum with the velocity hidden.

**Runtime:** CPU is enough (*Runtime → Change runtime type → CPU*). Then use *Runtime → Run all*.

@TIME@

**If the session is interrupted:** every finished run is saved, and running the experiment
cell again continues with the runs that are missing. The files are lost when Colab deletes
the machine, unless you set `SAVE_TO_DRIVE = True`, which keeps them in your Google Drive.
Keep the browser tab open while the cells are running.
""".replace("@TIME@", TIME)),
           code("""
TABULAR_SEEDS = 5         # training seeds for Dyna-Q; the book uses 10 and 50
DEEP_SEEDS = 2            # training seeds for the neural networks; the book uses 5
SAVE_TO_DRIVE = False     # True: keep finished runs in your Google Drive
"""),
           code("""
%pip install -q "gymnasium>=1.3" pytest matplotlib
import os, sys, platform
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
import gymnasium, numpy, keras, tensorflow as tf
print("python", sys.version.split()[0], "| tensorflow", tf.__version__, "| keras", keras.__version__,
      "| gymnasium", gymnasium.__version__, "| numpy", numpy.__version__, "|", platform.platform())
print("CPU cores:", os.cpu_count(), "| GPU:", tf.config.list_physical_devices("GPU") or "none")
"""),
           code("""
for d in ["chap04", "chap05", "chap06", "chap08", "chap09/results", "latex/tables", "latex/figures/chap09"]:
  os.makedirs(f"/content/rl_book/{d}", exist_ok=True)
%cd /content/rl_book/chap09
RUNS = "/content/rl_book/chap09/runs"
if SAVE_TO_DRIVE:
  from google.colab import drive
  drive.mount("/content/drive")
  RUNS = "/content/drive/MyDrive/rl_book_runs/chap09"
""")]
  cells.append(md("## The scripts"))
  for name in SCRIPTS:
    cells.append(code(f"%%writefile ../{name}\n" + (ROOT / name).read_text()))
  cells.append(code("%%writefile pytest.ini\n" + (ROOT / "pytest.ini").read_text()))
  cells += [md("## Tests (the slow ones are skipped)"),
            code('!CUDA_VISIBLE_DEVICES="" python -m pytest test_mbrl.py -q -W ignore'
                 ' -p no:cacheprovider -m "not slow"'),
            md("""
## The programs shown in the book

The small networks are trained on the CPU. The numbers will be similar to those in the
book, but not identical: rounding differs between processors and library versions, and
training amplifies such differences.
""")]
  for script, output in DEMOS:
    book = (ROOT / "latex" / "outputs" / output).read_text()
    cells.append(code(f'!CUDA_VISIBLE_DEVICES="" MPLBACKEND=Agg python {script}'))
    cells.append(md(f"Output of `{script}` in the book:\n```\n{book.rstrip()}\n```"))
  cells += [md("## Experiments"),
            code("""
!CUDA_VISIBLE_DEVICES="" python run_experiments.py --experiments taxi frozenlake --seeds {TABULAR_SEEDS} --jobs 2 --runs "{RUNS}"
!CUDA_VISIBLE_DEVICES="" python run_experiments.py --experiments pendulum hidden --seeds {DEEP_SEEDS} --jobs 2 --runs "{RUNS}"
"""),
            code("""
BOOK = """ + json.dumps(book_summary(), indent=1) + """
import json
runs = json.load(open("results/mbrl_results.json"))["runs"]
print(f"{'':46s}{'this run':>28s}{'book':>32s}")
for key, (mean, low, high, n) in BOOK.items():
  mine = [r["mean_return"] for r in runs if f"{r['experiment']} | {r['method']}" == key]
  text = (f"{sum(mine) / len(mine):.2f} [{min(mine):.2f}, {max(mine):.2f}] n={len(mine)}"
          if mine else "not run")
  print(f"{key:46s}{text:>28s}{f'{mean} [{low}, {high}] n={n}':>32s}")
print("\\nSuccess rate of the greedy policy")
for key in BOOK:
  mine = [r["success_rate"] for r in runs if f"{r['experiment']} | {r['method']}" == key and "success_rate" in r]
  if mine:
    print(f"{key:46s}" + " ".join(f"{x:.3f}" for x in mine))
"""),
            code("""
import glob
from IPython.display import Image, display
!python make_table.py && python make_figures.py
for f in sorted(glob.glob("../latex/figures/chap09/*.png")):
  print(f)
  display(Image(f, width=650))
"""),
            md("## Download the results"),
            code("""
!cd /content/rl_book && pip freeze > chap09/results/pip_freeze.txt && zip -qr /content/chap09_results.zip chap09/results latex/tables latex/figures/chap09
from google.colab import files
files.download("/content/chap09_results.zip")
""")]
  return {"cells": cells, "metadata": {"colab": {"provenance": []},
                                       "kernelspec": {"display_name": "Python 3", "name": "python3"},
                                       "language_info": {"name": "python"}},
          "nbformat": 4, "nbformat_minor": 0}


if __name__ == "__main__":
  out = HERE / "chap09_colab.ipynb"
  out.write_text(json.dumps(notebook(), indent=1) + "\n")
  print("Wrote", out)
