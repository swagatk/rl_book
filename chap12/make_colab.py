"""
Write chap12_colab.ipynb: a self-contained Google Colab notebook that
recreates the Chapter 12 scripts, runs the tests, the programs shown in
the book and the experiments, and compares the results with the book.
It is meant for a free Colab account.

Usage (from this folder):  python make_colab.py
"""
import json
import pathlib

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parent
SCRIPTS = ["chap05/dqn_utils.py", "chap05/buffer.py", "chap06/pg_utils.py"
           ] + ["chap12/" + s for s in [
               "balance.py", "rlhf.py", "dpo_exact.py", "cartpole_rlhf.py", "settings.py",
               "run_experiments.py", "make_table.py", "make_figures.py", "test_rlhf.py"]]
DEMOS = [("dpo_exact.py", "chap12_exact.out"), ("cartpole_rlhf.py", "chap12_cartpole.out")]


def md(text):
  return {"cell_type": "markdown", "metadata": {}, "source": text.strip("\n").splitlines(True)}


def code(text):
  return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
          "source": text.strip("\n").splitlines(True)}


TIME = """**Time:** on a free Colab CPU machine (two runs at a time), the experiment cell took about
10 minutes, calculated from the times of its eight runs. The tests and the book's programs come on top."""


def book_summary():
  """Mean, lowest and highest true return over the seeds in the book."""
  runs = json.loads((HERE / "results" / "rlhf_results.json").read_text())["runs"]
  groups = {}
  for r in runs:
    groups.setdefault(f"{r['method']} | {r['n_pairs']} | {r['beta']}",
                      []).append(r["results"]["true"])
  return {k: [round(sum(v) / len(v), 2), round(min(v), 2), round(max(v), 2), len(v)]
          for k, v in sorted(groups.items())}


def notebook():
  cells = [md("""
# Chapter 12: Reinforcement learning from human feedback (RLHF)

This notebook reproduces results in Chapter 12 of the free edition of the book: RLHF in
three stages and direct preference optimisation (DPO) on CartPole, with a simulated human.

**Runtime:** CPU is enough (*Runtime → Change runtime type → CPU*). Then use *Runtime → Run all*.

@TIME@

**If the session is interrupted:** every finished run is saved, and running the experiment
cell again continues with the runs that are missing. The files are lost when Colab deletes
the machine, unless you set `SAVE_TO_DRIVE = True`, which keeps them in your Google Drive.
Keep the browser tab open while the cells are running.
""".replace("@TIME@", TIME)),
           code("""
SEEDS = 1                 # training seeds; the book uses 5
SELECTION = "--quick"     # 8 of the 29 settings; "" runs all of them (many hours)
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
for d in ["chap05", "chap06", "chap12/results", "latex/tables", "latex/figures/chap12"]:
  os.makedirs(f"/content/rl_book/{d}", exist_ok=True)
%cd /content/rl_book/chap12
RUNS = "/content/rl_book/chap12/runs"
if SAVE_TO_DRIVE:
  from google.colab import drive
  drive.mount("/content/drive")
  RUNS = "/content/drive/MyDrive/rl_book_runs/chap12"
""")]
  cells.append(md("## The scripts"))
  for name in SCRIPTS:
    cells.append(code(f"%%writefile ../{name}\n" + (ROOT / name).read_text()))
  cells.append(code("%%writefile pytest.ini\n" + (ROOT / "pytest.ini").read_text()))
  cells += [md("## Tests (the slow ones are skipped)"),
            code('!CUDA_VISIBLE_DEVICES="" python -m pytest test_rlhf.py -q -W ignore'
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
runs = json.load(open("results/rlhf_results.json"))["runs"]
print("True return, mean [lowest, highest seed]")
for key, (mean, low, high, n) in BOOK.items():
  mine = [r["results"]["true"] for r in runs
          if f"{r['method']} | {r['n_pairs']} | {r['beta']}" == key]
  if mine:
    print(f"{key:26s} here {sum(mine) / len(mine):.2f} (n={len(mine)})   book {mean:.2f} [{low:.2f}, {high:.2f}] (n={n})")
"""),
            code("""
import glob
from IPython.display import Image, display
!python make_table.py && python make_figures.py
for f in sorted(glob.glob("../latex/figures/chap12/*.png")):
  print(f)
  display(Image(f, width=650))
"""),
            md("## Download the results"),
            code("""
!cd /content/rl_book && pip freeze > chap12/results/pip_freeze.txt && zip -qr /content/chap12_results.zip chap12/results latex/tables latex/figures/chap12
from google.colab import files
files.download("/content/chap12_results.zip")
""")]
  return {"cells": cells, "metadata": {"colab": {"provenance": []},
                                       "kernelspec": {"display_name": "Python 3", "name": "python3"},
                                       "language_info": {"name": "python"}},
          "nbformat": 4, "nbformat_minor": 0}


if __name__ == "__main__":
  out = HERE / "chap12_colab.ipynb"
  out.write_text(json.dumps(notebook(), indent=1) + "\n")
  print("Wrote", out)
