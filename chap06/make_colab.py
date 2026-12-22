"""
Write chap06_colab.ipynb: a self-contained Google Colab notebook that
recreates the Chapter 6 scripts, runs the tests, the programs shown in
the book and the experiments, and compares the results with the book.
It is meant for a free Colab account.

Usage (from this folder):  python make_colab.py
"""
import json
import pathlib

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parent
SCRIPTS = ["chap05/dqn_utils.py", "chap05/buffer.py", "chap05/curves.py"] + ["chap06/" + s for s in [
    "pg_utils.py", "utils.py", "reinforce.py", "ddpg.py", "ppo.py", "cp_reinforce.py",
    "pendu_ddpg.py", "pendu_ppo.py", "lunarlander_ppo.py", "run_experiments.py",
    "make_table.py", "make_figures.py", "test_pg.py"]]
DEMOS = [("cp_reinforce.py", "chap06_cartpole.out"), ("pendu_ddpg.py", "chap06_ddpg.out"),
         ("pendu_ppo.py", "chap06_ppo.out")]


def md(text):
  return {"cell_type": "markdown", "metadata": {}, "source": text.strip("\n").splitlines(True)}


def code(text):
  return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
          "source": text.strip("\n").splitlines(True)}


def book_summary():
  """Mean, lowest and highest return over the seeds in the book's results."""
  runs = json.loads((HERE / "results" / "pg_results.json").read_text())["runs"]
  groups = {}
  for r in runs:
    groups.setdefault(f"{r['experiment']} | {r['method']}", []).append(r["mean_return"])
  return {k: [round(sum(v) / len(v), 1), round(min(v), 1), round(max(v), 1), len(v)]
          for k, v in sorted(groups.items())}


def notebook():
  cells = [md("""
# Chapter 6: Policy gradient methods

This notebook reproduces the results in Chapter 6 of the free edition of the book: REINFORCE on
CartPole, DDPG and PPO on Pendulum, and REINFORCE and PPO on Lunar Lander.

**Runtime:** CPU is enough (*Runtime → Change runtime type → CPU*). The networks are small, and
a GPU would not make them faster. Then use *Runtime → Run all*.

**Time:** with the settings below, the experiments took about 35 minutes on a Colab CPU machine
(15 of them for Lunar Lander). The tests and the example programs come on top of that,
and take roughly another 20 minutes.

**If the session is interrupted:** every finished run is saved, and running the experiment
cell again continues with the runs that are missing. The files are lost when Colab deletes
the machine, unless you set `SAVE_TO_DRIVE = True`, which keeps them in your Google Drive.
Keep the browser tab open while the cells are running.
"""),
           code("""
SEEDS = 2               # training seeds for each method; the book uses 5
RUN_LUNARLANDER = True  # the longest runs
LUNARLANDER_SEEDS = 1   # the book uses 3
SAVE_TO_DRIVE = False   # True: keep finished runs in your Google Drive
"""),
           code("""
%pip install -q "gymnasium[box2d]>=1.3" ale-py opencv-python-headless pytest matplotlib
import os, sys, platform
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
import gymnasium, numpy, keras, tensorflow as tf
print("python", sys.version.split()[0], "| tensorflow", tf.__version__, "| keras", keras.__version__,
      "| gymnasium", gymnasium.__version__, "| numpy", numpy.__version__, "|", platform.platform())
print("CPU cores:", os.cpu_count(), "| GPU:", tf.config.list_physical_devices("GPU") or "none")
"""),
           code("""
for d in ["chap05", "chap06/results", "latex/tables", "latex/figures/chap06"]:
  os.makedirs(f"/content/rl_book/{d}", exist_ok=True)
%cd /content/rl_book/chap06
RUNS = "/content/rl_book/chap06/runs"
if SAVE_TO_DRIVE:
  from google.colab import drive
  drive.mount("/content/drive")
  RUNS = "/content/drive/MyDrive/rl_book_runs/chap06"
""")]
  cells.append(md("## The scripts"))
  for name in SCRIPTS:
    cells.append(code(f"%%writefile ../{name}\n" + (ROOT / name).read_text()))
  cells.append(code("%%writefile pytest.ini\n" + (ROOT / "pytest.ini").read_text()))
  cells += [md("## Tests (the slow ones are skipped)"),
            code('!CUDA_VISIBLE_DEVICES="" python -m pytest test_pg.py -q -W ignore'
                 ' -p no:cacheprovider -m "not slow"'),
            md("""
## The programs shown in the book

The small networks are trained on the CPU, which is faster for them than a GPU. The
numbers will be similar to those in the book, but not identical: rounding differs
between processors and library versions, and training amplifies such differences.
""")]
  for script, output in DEMOS:
    book = (ROOT / "latex" / "outputs" / output).read_text()
    cells.append(code(f'!CUDA_VISIBLE_DEVICES="" MPLBACKEND=Agg python {script}'))
    cells.append(md(f"Output of `{script}` in the book:\n```\n{book.rstrip()}\n```"))
  cells += [md("## Experiments"),
            code("""
!CUDA_VISIBLE_DEVICES="" python run_experiments.py --experiments cartpole pendulum --seeds {SEEDS} --jobs 2 --runs "{RUNS}"
if RUN_LUNARLANDER:
  !CUDA_VISIBLE_DEVICES="" python run_experiments.py --experiments lunarlander lunarlander_cont --seeds {LUNARLANDER_SEEDS} --jobs 2 --runs "{RUNS}"
"""),
            code("""
BOOK = """ + json.dumps(book_summary(), indent=1) + """
import json
runs = json.load(open("results/pg_results.json"))["runs"]
print(f"{'':46s}{'this run':>28s}{'book':>32s}")
for key, (mean, low, high, n) in BOOK.items():
  mine = [r["mean_return"] for r in runs if f"{r['experiment']} | {r['method']}" == key]
  text = (f"{sum(mine) / len(mine):.1f} [{min(mine):.1f}, {max(mine):.1f}] n={len(mine)}"
          if mine else "not run")
  print(f"{key:46s}{text:>28s}{f'{mean} [{low}, {high}] n={n}':>32s}")
"""),
            code("""
import glob
from IPython.display import Image, display
!python make_table.py && python make_figures.py
for f in sorted(glob.glob("../latex/figures/chap06/*_curves.png")):
  print(f)
  display(Image(f, width=650))
"""),
            md("## Download the results"),
            code("""
!cd /content/rl_book && pip freeze > chap06/results/pip_freeze.txt && zip -qr /content/chap06_results.zip chap06/results latex/tables latex/figures/chap06
from google.colab import files
files.download("/content/chap06_results.zip")
""")]
  return {"cells": cells, "metadata": {"colab": {"provenance": []},
                                       "kernelspec": {"display_name": "Python 3", "name": "python3"},
                                       "language_info": {"name": "python"}},
          "nbformat": 4, "nbformat_minor": 0}


if __name__ == "__main__":
  out = HERE / "chap06_colab.ipynb"
  out.write_text(json.dumps(notebook(), indent=1) + "\n")
  print("Wrote", out)
