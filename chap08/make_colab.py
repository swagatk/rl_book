"""
Write chap08_colab.ipynb: a self-contained Google Colab notebook that
recreates the Chapter 8 scripts, runs the tests, the programs shown in
the book and the experiments, and compares the results with the book.
It is meant for a free Colab account.

Usage (from this folder):  python make_colab.py
"""
import json
import pathlib

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parent
SCRIPTS = ["chap05/dqn_utils.py", "chap05/buffer.py", "chap05/curves.py", "chap06/pg_utils.py",
           "chap06/ddpg.py"] + ["chap08/" + s for s in [
               "sac_utils.py", "sac.py", "sac_value.py", "settings.py", "pendu_sac.py",
               "fetch_sac.py", "ll_sac.py", "run_experiments.py", "make_table.py",
               "make_figures.py", "test_sac.py"]]
DEMOS = [("pendu_sac.py", "chap08_pendulum.out"), ("fetch_sac.py", "chap08_fetch.out")]


def md(text):
  return {"cell_type": "markdown", "metadata": {}, "source": text.strip("\n").splitlines(True)}


def code(text):
  return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
          "source": text.strip("\n").splitlines(True)}


def book_summary():
  """Mean, lowest and highest return over the seeds in the book's results."""
  runs = json.loads((HERE / "results" / "sac_results.json").read_text())["runs"]
  groups = {}
  for r in runs:
    groups.setdefault(f"{r['experiment']} | {r['method']}", []).append(r["mean_return"])
  return {k: [round(sum(v) / len(v), 2), round(min(v), 2), round(max(v), 2), len(v)]
          for k, v in sorted(groups.items())}


def notebook():
  cells = [md("""
# Chapter 8: Soft actor-critic

This notebook reproduces the results in Chapter 8 of the free edition of the book: soft
actor-critic (SAC) on Pendulum, Lunar Lander with continuous actions, and the robot arm
FetchReachDense.

**Runtime:** CPU is enough (*Runtime → Change runtime type → CPU*). Then use *Runtime → Run all*.

**Time:** training took about 45 minutes on a Colab CPU machine with the settings below: 22 minutes
for Pendulum and FetchReachDense together (calculated from the times of the single runs), and 23
minutes for the Lunar Lander run. Installing the packages, the tests and the two short
example programs take extra time, which we did not measure.
Set `RUN_LUNARLANDER = False` for a shorter run.

**If the session is interrupted:** every finished run is saved, and running the experiment
cell again continues with the runs that are missing. The files are lost when Colab deletes
the machine, unless you set `SAVE_TO_DRIVE = True`, which keeps them in your Google Drive.
Keep the browser tab open while the cells are running.
"""),
           code("""
SEEDS = 2                 # training seeds on Pendulum and FetchReachDense; the book uses 5
RUN_LUNARLANDER = True    # one SAC agent on Lunar Lander: the slowest run by far
LUNARLANDER_SEEDS = 1     # the book uses 5
LUNARLANDER_METHODS = '"SAC"'   # add '"SAC with a value network"' for both versions
SAVE_TO_DRIVE = False     # True: keep finished runs in your Google Drive
"""),
           code("""
%pip install -q "gymnasium[box2d]>=1.3" "gymnasium-robotics>=1.4" ale-py opencv-python-headless pytest matplotlib
import os, sys, platform
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
import gymnasium, numpy, keras, tensorflow as tf
print("python", sys.version.split()[0], "| tensorflow", tf.__version__, "| keras", keras.__version__,
      "| gymnasium", gymnasium.__version__, "| numpy", numpy.__version__, "|", platform.platform())
print("CPU cores:", os.cpu_count(), "| GPU:", tf.config.list_physical_devices("GPU") or "none")
"""),
           code("""
for d in ["chap05", "chap06", "chap08/results", "latex/tables", "latex/figures/chap08"]:
  os.makedirs(f"/content/rl_book/{d}", exist_ok=True)
%cd /content/rl_book/chap08
RUNS = "/content/rl_book/chap08/runs"
if SAVE_TO_DRIVE:
  from google.colab import drive
  drive.mount("/content/drive")
  RUNS = "/content/drive/MyDrive/rl_book_runs/chap08"
""")]
  cells.append(md("## The scripts"))
  for name in SCRIPTS:
    cells.append(code(f"%%writefile ../{name}\n" + (ROOT / name).read_text()))
  cells.append(code("%%writefile pytest.ini\n" + (ROOT / "pytest.ini").read_text()))
  cells += [md("## Tests (the slow ones are skipped)"),
            code('!CUDA_VISIBLE_DEVICES="" python -m pytest test_sac.py -q -W ignore'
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
!CUDA_VISIBLE_DEVICES="" python run_experiments.py --experiments pendulum fetch --seeds {SEEDS} --jobs 2 --runs "{RUNS}"
if RUN_LUNARLANDER:
  !CUDA_VISIBLE_DEVICES="" python run_experiments.py --experiments lunarlander --methods {LUNARLANDER_METHODS} --seeds {LUNARLANDER_SEEDS} --jobs 2 --runs "{RUNS}"
"""),
            code("""
BOOK = """ + json.dumps(book_summary(), indent=1) + """
import json
runs = json.load(open("results/sac_results.json"))["runs"]
print(f"{'':46s}{'this run':>28s}{'book':>32s}")
for key, (mean, low, high, n) in BOOK.items():
  mine = [r["mean_return"] for r in runs if f"{r['experiment']} | {r['method']}" == key]
  text = (f"{sum(mine) / len(mine):.2f} [{min(mine):.2f}, {max(mine):.2f}] n={len(mine)}"
          if mine else "not run")
  print(f"{key:46s}{text:>28s}{f'{mean} [{low}, {high}] n={n}':>32s}")
for r in runs:
  if r["success_rate"] is not None:
    print(f"{r['method']:26s} seed {r['seed']}: success rate {r['success_rate']:.2f}")
"""),
            code("""
import glob
from IPython.display import Image, display
!python make_table.py && python make_figures.py
for f in sorted(glob.glob("../latex/figures/chap08/*.png")):
  print(f)
  display(Image(f, width=650))
"""),
            md("## Download the results"),
            code("""
!cd /content/rl_book && pip freeze > chap08/results/pip_freeze.txt && zip -qr /content/chap08_results.zip chap08/results latex/tables latex/figures/chap08
from google.colab import files
files.download("/content/chap08_results.zip")
""")]
  return {"cells": cells, "metadata": {"colab": {"provenance": []},
                                       "kernelspec": {"display_name": "Python 3", "name": "python3"},
                                       "language_info": {"name": "python"}},
          "nbformat": 4, "nbformat_minor": 0}


if __name__ == "__main__":
  out = HERE / "chap08_colab.ipynb"
  out.write_text(json.dumps(notebook(), indent=1) + "\n")
  print("Wrote", out)
