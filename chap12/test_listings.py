"""
Check that every code listing in latex/chap12.tex is a verbatim excerpt
of a script in chap12/, that the printed program outputs in the chapter
have the form that the scripts print now, and that the Colab notebook is current.
"""
import importlib.util
import json
import os
import re
import subprocess
import sys

import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
TEX = os.path.join(ROOT, "latex", "chap12.tex")
N_LISTINGS = 6
DEMOS = [("dpo_exact.py", "chap12_exact.out"),
         ("cartpole_rlhf.py", "chap12_cartpole.out")]


def load(name):
  """Import a module of this folder without clashing with other chapters."""
  spec = importlib.util.spec_from_file_location(f"chap12_{name}",
                                                os.path.join(HERE, name + ".py"))
  module = importlib.util.module_from_spec(spec)
  sys.path.insert(0, HERE)
  try:
    spec.loader.exec_module(module)
  finally:
    sys.path.remove(HERE)
  return module


def listings():
  text = open(TEX).read()
  return re.findall(r"\\begin\{pygments\}\[[^\]]*\]\{python\}\n(.*?)\n\s*\\end\{pygments\}",
                    text, flags=re.S)


def scripts():
  return {f: open(os.path.join(HERE, f)).read()
          for f in os.listdir(HERE) if f.endswith(".py")}


def test_chapter_has_listings():
  assert len(listings()) == N_LISTINGS


@pytest.mark.parametrize("index", range(N_LISTINGS))
def test_listing_is_excerpt_of_a_script(index):
  block = listings()[index].rstrip()
  assert any(block in src for src in scripts().values()), block[:200]


def test_listings_are_up_to_date():
  text = open(TEX).read()
  assert load("update_listings").update(text) == text, "run update_listings.py"


def test_listing_lines_fit_the_page():
  for block in listings():
    for line in block.splitlines():
      assert len(line) <= 70, line


def test_colab_notebook_is_up_to_date():
  with open(os.path.join(HERE, "chap12_colab.ipynb")) as f:
    nb = json.load(f)
  assert nb == json.loads(json.dumps(load("make_colab").notebook())), \
      "run make_colab.py"


def test_tables_are_up_to_date():
  module = load("make_table")
  for name, text in module.tables(module.load()).items():
    assert open(os.path.join(ROOT, "latex", "tables", name)).read() == text


@pytest.mark.slow
@pytest.mark.parametrize("demo,output", DEMOS)
def test_printed_output_is_current(demo, output):
  env = dict(os.environ, MPLBACKEND="Agg")
  fresh = subprocess.run([sys.executable, demo], cwd=HERE, capture_output=True,
                         text=True, check=True, env=env).stdout
  book = open(os.path.join(ROOT, "latex", "outputs", output)).read()
  # training is reproducible on one machine with the same number of
  # threads, but the numbers can differ between CPUs and library versions, so compare only the wording
  words = lambda text: re.sub(r"-?\d+(\.\d+)?|\s+", "", text)
  assert words(fresh) == words(book)
  if demo == "dpo_exact.py":            # no random numbers
    values = [np.array(re.findall(r"-?\d+\.\d+", x), float) for x in (fresh, book)]
    np.testing.assert_allclose(*values, atol=0.0015)
