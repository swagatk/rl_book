"""
Write chap11_colab.ipynb: a self-contained Google Colab notebook that
recreates the Chapter 11 scripts, runs the tests, the programs shown in
the book and the experiments, and compares the results with the book.
It is meant for a free Colab account.

Usage (from this folder):  python make_colab.py
"""
import json
import pathlib

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parent
SCRIPTS = ["chap05/dqn_utils.py", "chap05/buffer.py", "chap06/pg_utils.py", "chap06/ddpg.py",
           "chap08/sac_utils.py", "chap10/act.py", "chap10/experts.py", "chap10/settings.py"
           ] + ["chap11/" + s for s in [
               "diffusion.py", "obstacle.py", "baselines.py", "obstacle_dp.py", "pick_dp.py",
               "settings.py", "run_experiments.py", "sides.py", "controls.py",
               "latency.py", "make_table.py", "make_figures.py",
               "test_diffusion.py"]]
DEMOS = [("obstacle_dp.py", "chap11_obstacle.out"), ("pick_dp.py", "chap11_pick.out")]


def md(text):
  return {"cell_type": "markdown", "metadata": {}, "source": text.strip("\n").splitlines(True)}


def code(text):
  return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
          "source": text.strip("\n").splitlines(True)}


TIME = """**Time:** the experiments took about 45 minutes on a free Colab CPU machine with the settings
below (4 runs, two at a time). The tests and the two programs from the book run before them. Their
time was not recorded; we estimate about half an hour."""


def book_summary():
  """Mean, lowest and highest success rate over the seeds in the book."""
  runs = json.loads((HERE / "results" / "diffusion_results.json").read_text())["runs"]
  groups = {}
  for r in runs:
    for mode, result in r["results"].items():
      groups.setdefault(f"{r['task']} | {r['policy']} | {mode}",
                        []).append(result["success_rate"])
  return {k: [round(sum(v) / len(v), 2), round(min(v), 2), round(max(v), 2), len(v)]
          for k, v in sorted(groups.items())}


def notebook():
  cells = [md("""
# Chapter 11: Imitation learning with Diffusion Policy

This notebook reproduces results in Chapter 11 of the free edition of the book: Diffusion Policy on
a small task with an obstacle and on the robot arm of Chapter 10.

**Runtime:** CPU is enough (*Runtime → Change runtime type → CPU*). Then use *Runtime → Run all*.

@TIME@

**If the session is interrupted:** every finished run is saved, and running the experiment
cell again continues with the runs that are missing. The files are lost when Colab deletes
the machine, unless you set `SAVE_TO_DRIVE = True`, which keeps them in your Google Drive.
Keep the browser tab open while the cells are running.
""".replace("@TIME@", TIME)),
           code("""
SEEDS = 1                 # training seeds; the book uses 5
SELECTION = "--quick"     # 4 of the 14 settings; "" runs all of them (many hours)
SAVE_TO_DRIVE = False     # True: keep finished runs in your Google Drive
"""),
           code("""
%pip install -q "gymnasium[box2d]>=1.3" "gymnasium-robotics>=1.4" pytest matplotlib
import os, sys, platform
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
import gymnasium, numpy, keras, tensorflow as tf
print("python", sys.version.split()[0], "| tensorflow", tf.__version__, "| keras", keras.__version__,
      "| gymnasium", gymnasium.__version__, "| numpy", numpy.__version__, "|", platform.platform())
print("CPU cores:", os.cpu_count(), "| GPU:", tf.config.list_physical_devices("GPU") or "none")
"""),
           code("""
for d in ["chap05", "chap06", "chap08", "chap10", "chap11/results", "latex/tables", "latex/figures/chap11"]:
  os.makedirs(f"/content/rl_book/{d}", exist_ok=True)
%cd /content/rl_book/chap11
RUNS = "/content/rl_book/chap11/runs"
if SAVE_TO_DRIVE:
  from google.colab import drive
  drive.mount("/content/drive")
  RUNS = "/content/drive/MyDrive/rl_book_runs/chap11"
""")]
  cells.append(md("## The scripts"))
  for name in SCRIPTS:
    cells.append(code(f"%%writefile ../{name}\n" + (ROOT / name).read_text()))
  cells.append(code("%%writefile pytest.ini\n" + (ROOT / "pytest.ini").read_text()))
  cells += [md("## Tests (the slow ones are skipped)"),
            code('!CUDA_VISIBLE_DEVICES="" python -m pytest test_diffusion.py -q -W ignore'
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
!CUDA_VISIBLE_DEVICES="" python run_experiments.py {SELECTION} --seeds {SEEDS} --jobs 2 --runs "{RUNS}"
"""),
            code("""
BOOK = """ + json.dumps(book_summary(), indent=1) + """
import json
runs = json.load(open("results/diffusion_results.json"))["runs"]
print("Success rates, mean [lowest, highest seed]")
for key, (mean, low, high, n) in BOOK.items():
  task, policy, mode = key.split(" | ")
  mine = [r["results"][mode]["success_rate"] for r in runs
          if (r["task"], r["policy"]) == (task, policy)]
  if mine:
    print(f"{key:52s} here {sum(mine) / len(mine):.2f} (n={len(mine)})   book {mean:.2f} [{low:.2f}, {high:.2f}] (n={n})")
"""),
            code("""
import glob
from IPython.display import Image, display
!python latency.py && python make_table.py && python make_figures.py
for f in sorted(glob.glob("../latex/figures/chap11/*.png")):
  print(f)
  display(Image(f, width=650))
"""),
            md("## Download the results"),
            code("""
!cd /content/rl_book && pip freeze > chap11/results/pip_freeze.txt && zip -qr /content/chap11_results.zip chap11/results latex/tables latex/figures/chap11
from google.colab import files
files.download("/content/chap11_results.zip")
""")]
  return {"cells": cells, "metadata": {"colab": {"provenance": []},
                                       "kernelspec": {"display_name": "Python 3", "name": "python3"},
                                       "language_info": {"name": "python"}},
          "nbformat": 4, "nbformat_minor": 0}


if __name__ == "__main__":
  out = HERE / "chap11_colab.ipynb"
  out.write_text(json.dumps(notebook(), indent=1) + "\n")
  print("Wrote", out)
